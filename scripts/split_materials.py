"""读取17篇统一解析入口，构建候选知识块，不更新现有索引。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scope_rag.ingestion.admission import apply_admission, load_review
from scope_rag.ingestion.policy_chunks import CONFIG, build_document, excluded_image


# 功能：读取项目内文件，校验记录哈希并拒绝越界路径。
def checked(root, relative, digest=None):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("输入路径超出项目")
    raw = path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("输入哈希变化：" + relative)
    return raw


# 功能：验证片段预算、来源和父依赖，以及每个原始切分单元被连续覆盖。
def validate(chunks, parents, count):
    mapping = {p["parent_id"]: p for p in parents}
    if len(mapping) != len(parents) or len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("标识重复")
    groups = {}
    for c in chunks:
        if c["token_count"] != count(c["retrieval_text"]) or c["token_count"] > 480:
            raise ValueError("token预算不符")
        if len(c["text"]) > CONFIG["max_chars"]:
            raise ValueError("字符预算不符")
        for pid in [c["parent_id"], c["complete_unit_id"], *c["required_parent_ids"]]:
            if pid not in mapping or mapping[pid]["source_id"] != c["source_id"]:
                raise ValueError("父依赖缺失或跨来源")
        original = mapping[c["complete_unit_id"]]["text"]
        span = c["unit_span"]
        if original[span["start"] : span["end"]] != c["text"]:
            raise ValueError("单元内位置错误")
        groups.setdefault(c["complete_unit_id"], []).append(span)
    for pid, spans in groups.items():
        end = 0
        for span in sorted(spans, key=lambda span: span["start"]):
            if span["start"] > end:
                raise ValueError("切分单元存在缺口")
            end = max(end, span["end"])
        if end != len(mapping[pid]["text"]):
            raise ValueError("单元尾部遗漏")


# 功能：按统一清单加载已解析材料，隔离业务待审核状态，保存可重复生成的候选输出。
def run(root, tokenizer_path):
    manifest_raw = checked(root, "data/processed/materials-manifest.json")
    documents = json.loads(manifest_raw)["documents"]
    reviewed, review_digest = load_review(root, manifest_raw)
    governance_path = "evaluation/reports/policy-scope-and-conflicts.json"
    governance_raw = checked(root, governance_path)
    governance = json.loads(governance_raw)
    profiles = {p["source_id"]: p for p in governance["profiles"]}
    conflicts = {}
    for issue in governance["issues"]:
        for evidence in issue["evidence"]:
            sid = evidence.get("source_id")
            if not sid and evidence.get("artifact_path"):
                sid = Path(evidence["artifact_path"]).parts[2]
            if sid and issue["classification"].startswith("unresolved"):
                conflicts.setdefault(sid, []).append(issue["id"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    # 功能：使用实际BGE分词器计数，包括特殊token，不运行向量模型。
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=True).ids)

    chunks, parents, excluded, document_stats = [], [], [], []
    for document in documents:
        meta = json.loads(checked(root, document["parse_path"], document["parse_sha256"]))
        structure = json.loads(
            checked(root, document["structure_path"], document["structure_sha256"])
        )
        # 解析阶段字符位置基于通用换行文本；文件哈希仍按原始字节校验。
        body = checked(root, document["body_path"], document["body_sha256"]).decode("utf-8")
        body = body.replace("\r\n", "\n").replace("\r", "\n")
        checked(root, structure["raw_path"], structure["raw_sha256"])
        if document["technical_check"] != "passed":
            raise ValueError("资料技术检查未通过")
        images = {}
        for b in structure["blocks"]:
            span = b["preview_span"]
            if body[span["start"] : span["end"]] != b["text"]:
                raise ValueError("输入预览位置错误")
            if b["type"] == "image":
                image = b["image"]
                if excluded_image(meta["source_id"], image["number"]):
                    continue
                checked(root, image["local_path"], image["sha256"])
                images[b["block_id"]] = json.loads(
                    checked(
                        root, image["recognized_content_path"], image["recognized_content_sha256"]
                    )
                )
        result = build_document(
            meta,
            structure,
            images,
            profiles[meta["source_id"]],
            list(dict.fromkeys(conflicts.get(meta["source_id"], []))),
            count,
        )
        chunks.extend(result["chunks"])
        parents.extend(result["parents"])
        excluded.extend(result["excluded"])
        document_stats.append(
            {
                "source_id": meta["source_id"],
                "chunks": len(result["chunks"]),
                "units": result["unit_count"],
                "excluded": len(result["excluded"]),
                "review_status": meta["review_status"],
            }
        )
    apply_admission(chunks, parents, reviewed)
    validate(chunks, parents, count)
    destination = root / "data/processed/chunks_v2"
    destination.mkdir(exist_ok=True)
    output = {
        "schema_version": 2,
        "config": CONFIG,
        "chunks": chunks,
        "status": "reviewed_local_snapshot_with_quarantine",
        "index_admission_approved": all(c["index_admission_approved"] for c in chunks),
    }
    parent_output = {
        "schema_version": 2,
        "parents": parents,
        "note": "父上下文不直接向量化，生成时展开仍需控制预算。",
    }
    hashes = {}
    for name, value in [("chunks.json", output), ("parents.json", parent_output)]:
        path = destination / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {
        "documents": len(documents),
        "chunks": len(chunks),
        "parents": len(parents),
        "max_tokens": max(c["token_count"] for c in chunks),
        "max_content_chars": max(len(c["text"]) for c in chunks),
        "by_kind": dict(Counter(c["kind"] for c in chunks)),
        "fragment_chunks": sum(
            len([p for p in chunks if p["complete_unit_id"] == c["complete_unit_id"]]) > 1
            for c in chunks
        ),
        "excluded_units": len(excluded),
        "admitted_chunks": sum(c["index_admission_approved"] for c in chunks),
        "quarantined_chunks": sum(not c["index_admission_approved"] for c in chunks),
    }
    report = {
        "summary": summary,
        "documents": document_stats,
        "excluded": excluded,
        "checks": "hashes_tokens_unit_coverage_parent_references_passed",
        "limitations": [
            "准入仅表示用户审核后的本地快照；冲突、未知范围及截断内容仍隔离，不表示政策实时有效。",
            "旧退款表图片隔离，原图缺口不补写。",
            "已展开显式必需父上下文，不保证自动找全跨章节例外。",
            "500字符和60字符重叠是初始参数，未证明为最优。",
        ],
        "index_updated": False,
    }
    meta = {
        "schema_version": 2,
        "config": CONFIG,
        "files": hashes,
        "input_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "scope_report_sha256": hashlib.sha256(governance_raw).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "manual_review_sha256": review_digest,
        "summary": summary,
        "index_admission_approved": all(c["index_admission_approved"] for c in chunks),
    }
    (destination / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (root / "evaluation/reports/chunking-v2.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    preview = [
        "# 知识块候选预览",
        "",
        "已审核本地快照与隔离项混合；逐块准入状态见chunks.json，父上下文见parents.json。",
        "",
    ]
    for c in chunks:
        preview.extend(
            [
                "## " + c["chunk_id"],
                "",
                f"{c['source_id']}｜{c['kind']}｜{c['token_count']} token",
                "",
                c["retrieval_text"],
                "",
            ]
        )
    (destination / "preview.md").write_text("\n".join(preview), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


# 功能：提供命令行入口；使用既有本地分词器，不下载模型。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx\tokenizer.json"),
    )
    args = parser.parse_args()
    run(Path(__file__).resolve().parents[1], args.tokenizer)


if __name__ == "__main__":
    main()
