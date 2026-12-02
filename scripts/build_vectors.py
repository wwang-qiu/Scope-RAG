"""为开发候选片段生成本地向量文件，尚不提供在线检索服务。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scope_rag.retrieval.embedding import BgeEncoder


# 功能：验证片段、正文及token预算，生成向量并保存行号到Chunk的映射。
def build(chunks_path: Path, model_dir: Path, output: Path) -> None:
    if output.exists():
        raise ValueError("输出目录已存在，不覆盖已有结果")
    root = Path(__file__).resolve().parents[1]
    source_bytes = chunks_path.read_bytes()
    bundle = json.loads(source_bytes)
    chunks = bundle["chunks"]
    ids = [chunk["chunk_id"] for chunk in chunks]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("片段为空或存在重复编号")
    encoder = BgeEncoder(model_dir)
    tokenizer_hash = hashlib.sha256((model_dir / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_hash != bundle["tokenizer_sha256"]:
        raise ValueError("编码分词器与切分时使用的不一致")
    for chunk in chunks:
        raw = (root / chunk["body_path"]).read_bytes()
        body = raw.decode("utf-8")
        span = chunk["source_span"]
        if hashlib.sha256(raw).hexdigest() != chunk["body_sha256"]:
            raise ValueError("来源正文已变化")
        if body[span["start"] : span["end"]] != chunk["text"]:
            raise ValueError("片段与原文位置不一致")
        count = len(encoder.tokenizer.encode(chunk["retrieval_text"], add_special_tokens=True).ids)
        if count != chunk["token_count"] or count > bundle["token_budget"]:
            raise ValueError("实际token数量与切分记录不一致或超预算")
        if any(context not in ids for context in chunk["required_context_ids"]):
            raise ValueError("片段引用的必要上下文缺失")
    vectors = encoder.encode([chunk["retrieval_text"] for chunk in chunks])
    if vectors.shape != (len(chunks), 512):
        raise ValueError("向量行数或维度不符")
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "embeddings.npy", vectors, allow_pickle=False)
    (output / "chunks.json").write_bytes(source_bytes)
    manifest = {
        "schema_version": 1,
        "status": "development_candidate",
        "chunk_count": len(chunks),
        "dimension": 512,
        "dtype": str(vectors.dtype),
        "row_to_chunk_id": ids,
        "model": encoder.manifest,
        "document_query_instruction_applied": False,
        "chunks_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "vectors_sha256": hashlib.sha256((output / "embeddings.npy").read_bytes()).hexdigest(),
        "note": "仅本地开发数据，不表示在线检索、生成及证据展开已完成",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    saved = np.load(output / "embeddings.npy", allow_pickle=False)
    if saved.shape != vectors.shape or not np.allclose(np.linalg.norm(saved, axis=1), 1, atol=1e-5):
        raise ValueError("落盘向量验证失败")
    print(json.dumps({"chunks": len(chunks), "shape": list(saved.shape), "output": str(output)}))


# 功能：读取片段、模型及输出目录配置，执行向量构建并报告错误。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.chunks.resolve(), args.model_dir.resolve(), args.output.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"向量构建失败：{exc}\n")


if __name__ == "__main__":
    main()
