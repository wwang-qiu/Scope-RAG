"""为结构化切分结果生成开发候选向量，保留父上下文，不发布在线索引。"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from scope_rag.retrieval.embedding import BgeEncoder


# 功能：读取项目内文件并核对哈希，拒绝变化的来源和越界路径。
def checked(root, relative, expected=None):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("文件路径超出项目")
    raw = path.read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("文件哈希变化：" + str(relative))
    return raw


# 功能：检查向量行数、维度、数值和L2归一化，避免错误映射或非法向量落盘。
def validate_vectors(vectors, count, dimension):
    if vectors.shape != (count, dimension) or vectors.dtype != np.float32:
        raise ValueError("向量形状或类型不符")
    if not np.isfinite(vectors).all():
        raise ValueError("向量存在非有限数值")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("向量没有正确归一化")


# 功能：验证切分依赖、正文和父上下文，分批编码并保存可追溯的开发向量包。
def build(root, model_dir, output, batch_size=16):
    if batch_size < 1:
        raise ValueError("批大小必须大于零")
    output = output.resolve()
    if not output.is_relative_to(root / "data/vectors"):
        raise ValueError("输出应位于data/vectors下，避免覆盖在线索引")
    if output.exists():
        raise ValueError("输出已存在，请先核对已有向量包，不覆盖")
    base = "data/processed/chunks_v2/"
    manifest_raw = checked(root, base + "manifest.json")
    source = json.loads(manifest_raw)
    chunk_raw = checked(root, base + "chunks.json", source["files"]["chunks.json"])
    parent_raw = checked(root, base + "parents.json", source["files"]["parents.json"])
    materials = json.loads(
        checked(root, "data/processed/materials-manifest.json", source["input_manifest_sha256"])
    )
    checked(
        root, "evaluation/reports/policy-scope-and-conflicts.json", source["scope_report_sha256"]
    )
    for doc in materials["documents"]:
        for kind in ("body", "structure", "parse"):
            checked(root, doc[kind + "_path"], doc[kind + "_sha256"])
    bundle = json.loads(chunk_raw)
    chunks = bundle["chunks"]
    parents = json.loads(parent_raw)["parents"]
    if bundle["schema_version"] != 2 or not chunks:
        raise ValueError("需要非空的V2切分结果")
    ids = [c["chunk_id"] for c in chunks]
    mapping = {p["parent_id"]: p for p in parents}
    if len(set(ids)) != len(ids) or len(mapping) != len(parents):
        raise ValueError("知识块或父上下文ID重复")
    encoder = BgeEncoder(model_dir)
    tokenizer_hash = hashlib.sha256((model_dir / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_hash != source["tokenizer_sha256"]:
        raise ValueError("编码与切分的tokenizer不一致")
    bodies = {}
    for chunk in chunks:
        raw = checked(root, chunk["body_path"], chunk["body_sha256"])
        body = bodies.setdefault(
            chunk["body_path"], raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        )
        span = chunk["locator"]["preview_span"]
        if not 0 <= span["start"] < span["end"] <= len(body):
            raise ValueError("原文定位越界")
        for pid in [chunk["parent_id"], chunk["complete_unit_id"], *chunk["required_parent_ids"]]:
            if pid not in mapping or mapping[pid]["source_id"] != chunk["source_id"]:
                raise ValueError("父上下文缺失或跨文档")
        original = mapping[chunk["complete_unit_id"]]["text"]
        unit = chunk["unit_span"]
        if original[unit["start"] : unit["end"]] != chunk["text"]:
            raise ValueError("知识块与逻辑单元位置不符")
        count = len(encoder.tokenizer.encode(chunk["retrieval_text"], add_special_tokens=True).ids)
        if count != chunk["token_count"] or count > bundle["config"]["max_tokens"]:
            raise ValueError("token数量变化或超出预算")
    batches = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        # 复用本地编码器；此批次调度不代表ONNX已经采用动态padding批量推理。
        vectors = encoder.encode([c["retrieval_text"] for c in batch], is_query=False)
        validate_vectors(vectors, len(batch), encoder.manifest["embedding_dimension"])
        batches.append(vectors)
        print(f"encoded {min(start + batch_size, len(chunks))}/{len(chunks)}", flush=True)
    vectors = np.concatenate(batches, axis=0)
    validate_vectors(vectors, len(chunks), encoder.manifest["embedding_dimension"])
    output.parent.mkdir(parents=True, exist_ok=True)
    # 同卷临时目录中全部写完并校验，再重命名发布，失败不会留下半成品向量包。
    with tempfile.TemporaryDirectory(prefix=".vectors-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        np.save(stage / "embeddings.npy", vectors, allow_pickle=False)
        (stage / "chunks.json").write_bytes(chunk_raw)
        (stage / "parents.json").write_bytes(parent_raw)
        manifest = {
            "schema_version": 2,
            "status": "development_candidate",
            "index_admission_approved": False,
            "chunk_count": len(chunks),
            "parent_count": len(parents),
            "dimension": vectors.shape[1],
            "dtype": str(vectors.dtype),
            "row_to_chunk_id": ids,
            "model": encoder.manifest,
            "tokenizer_sha256": tokenizer_hash,
            "input_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "files": {
                name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
                for name in ("embeddings.npy", "chunks.json", "parents.json")
            },
            "document_query_instruction_applied": False,
            "online_index_updated": False,
            "note": "候选向量保留审核、冲突和父上下文引用；尚未接入在线检索及父上下文展开。",
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_vectors(
            np.load(stage / "embeddings.npy", allow_pickle=False), len(chunks), vectors.shape[1]
        )
        stage.rename(output)
    print(json.dumps({"shape": list(vectors.shape), "output": str(output)}, ensure_ascii=False))


# 功能：配置本地模型和候选向量输出位置，不下载模型，不调用付费API。
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"),
    )
    parser.add_argument("--output", type=Path, default=root / "data/vectors/policies_v2")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    try:
        build(root, args.model_dir, args.output, args.batch_size)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"向量化失败：{exc}\n")


if __name__ == "__main__":
    main()
