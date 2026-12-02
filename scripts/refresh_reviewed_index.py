"""按审核记录更新候选快照；只复用完全一致的检索正文向量，保留隔离项。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle


# 功能：重建准入元数据并复用已核验的原向量，发布新集合，核对实际审核过滤。
def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/vectors/policies_v2"
    previous = PolicyBundle(root, directory)
    cache = {
        (c["source_id"], c["retrieval_text"]): previous.vectors[i]
        for i, c in enumerate(previous.chunks)
    }
    subprocess.run([sys.executable, "scripts/split_materials.py"], cwd=root, check=True)
    base = root / "data/processed/chunks_v2"
    chunk_raw = (base / "chunks.json").read_bytes()
    parent_raw = (base / "parents.json").read_bytes()
    chunks = json.loads(chunk_raw)["chunks"]
    vectors = np.stack([cache[(c["source_id"], c["retrieval_text"])] for c in chunks])
    # 在所有正文均找到对应向量后才更新向量包；文字变化时需走正常向量化流程。
    np.save(directory / "embeddings.npy", vectors, allow_pickle=False)
    (directory / "chunks.json").write_bytes(chunk_raw)
    (directory / "parents.json").write_bytes(parent_raw)
    manifest = dict(previous.manifest)
    manifest["input_manifest_sha256"] = hashlib.sha256(
        (base / "manifest.json").read_bytes()
    ).hexdigest()
    manifest["row_to_chunk_id"] = [c["chunk_id"] for c in chunks]
    manifest["files"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("embeddings.npy", "chunks.json", "parents.json")
    }
    manifest["status"] = "reviewed_local_snapshot_with_quarantine"
    manifest["metadata_revision"] = "manual_review_admission_20261130"
    manifest["note"] = "本地快照准入与隔离并存；政策实时有效性未核实。"
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    bundle = PolicyBundle(root, directory)
    store = MilvusPolicyStore(bundle)
    try:
        store.ingest()
        store.verify()
        # 直接核对Milvus过滤得到的全部准入主键，不产生生成请求。
        rows = store.client.query(
            collection_name=store.collection,
            filter="index_admission_approved == true",
            output_fields=["chunk_id"],
            limit=10000,
            consistency_level="Strong",
        )
        expected = {c["chunk_id"] for c in chunks if c["index_admission_approved"]}
        if {r["chunk_id"] for r in rows} != expected:
            raise ValueError("数据库审核过滤与本地准入结果不一致")
    finally:
        store.client.close()
    reasons = {}
    for c in chunks:
        for reason in c["admission_reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
    report = {
        "collection": bundle.collection,
        "total_chunks": len(chunks),
        "admitted_chunks": len(expected),
        "quarantined_chunks": len(chunks) - len(expected),
        "reused_vectors": len(chunks),
        "quarantine_reasons_overlapping": reasons,
        "milvus_admission_filter_verified": True,
        "policy_effectiveness_verified": False,
        "production_release": False,
    }
    output = root / "evaluation/reports/manual-review-admission.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
