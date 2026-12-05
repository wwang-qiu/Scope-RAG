"""同题同语料比较向量、混合、重排；本地精确向量参考实现，不冒充Milvus服务性能。"""

import hashlib
import json
import time
from pathlib import Path

from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.hybrid import HybridPolicySearch
from scope_rag.retrieval.milvus_store import PolicyBundle, scope_filter
from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch
from scope_rag.retrieval.scope_rules import scope_matches


class ExactReferenceStore:
    # 功能：加载同一已验证向量快照，供无Milvus环境下的离线算法对照。
    def __init__(self, bundle):
        self.bundle, self.collection = bundle, bundle.collection
        self.cache = {}

    # 功能：复用相同查询向量，按与服务一致的范围准入过滤做精确余弦排名。
    def search(self, question, encoder, seller_type, category, top_k=5, allow_candidates=False):
        if encoder.manifest != self.bundle.manifest["model"]:
            raise ValueError("编码模型与知识库不一致")
        if question not in self.cache:
            self.cache[question] = encoder.encode([question], is_query=True)[0]
        rows = [
            i
            for i, c in enumerate(self.bundle.chunks)
            if scope_matches(c, seller_type, category)
            and (allow_candidates or c["index_admission_approved"])
        ]
        scores = self.bundle.vectors[rows] @ self.cache[question] if rows else []
        ordered = sorted(zip(rows, scores, strict=True), key=lambda p: (-float(p[1]), p[0]))
        return {
            "collection": self.collection,
            "filter": scope_filter(seller_type, category),
            "hits": [
                {
                    **self.bundle.chunks[i],
                    "rank": rank,
                    "score": float(score),
                    "score_type": "cosine",
                }
                for rank, (i, score) in enumerate(ordered[:top_k], 1)
            ],
        }


# 功能：冻结当前可回答用例的指定证据标注，计算同口径命中和指定证据覆盖变化。
def main():
    root = Path(__file__).resolve().parents[1]
    raw = (root / "evaluation/v1-acceptance-cases.json").read_bytes()
    cases = [c for c in json.loads(raw)["cases"] if c.get("expected_ids")]
    bundle = PolicyBundle(root, root / "data/vectors/policies")
    for case in cases:
        if any(
            cid not in bundle.by_id or not bundle.by_id[cid]["index_admission_approved"]
            for cid in case["expected_ids"]
        ):
            raise ValueError("评测标注与当前准入快照不一致，禁止静默改标签")
    models = Path("C:/Users/Public/ScopeRAGModels")
    encoder = BgeEncoder(models / "bge-small-zh-v1.5-onnx")
    dense = ExactReferenceStore(bundle)
    hybrid = HybridPolicySearch(dense)
    rerank = RerankedPolicySearch(hybrid, BgeCrossEncoder(models / "bge-reranker-base-onnx"))
    results, metrics = {}, {}
    for name, retriever in (("dense", dense), ("hybrid", hybrid), ("rerank", rerank)):
        rows = []
        for case in cases:
            start = time.perf_counter()
            hit = retriever.search(
                case["question"], encoder, case["seller_type"], case["category"], 5, False
            )
            ids = [h["chunk_id"] for h in hit["hits"]]
            gold = set(case["expected_ids"])
            found = gold & set(ids)
            first = next((i for i, cid in enumerate(ids, 1) if cid in gold), None)
            rows.append(
                {
                    "id": case["id"],
                    "hit_at_1": first == 1,
                    "hit_at_5": first is not None,
                    "rank": first,
                    "ids": ids,
                    "designated_evidence_precision": len(found) / len(ids) if ids else 0,
                    "designated_evidence_recall": len(found) / len(gold),
                    "elapsed_seconds": round(time.perf_counter() - start, 4),
                }
            )
        n = len(rows)
        metrics[name] = {
            "hit_at_1": sum(r["hit_at_1"] for r in rows) / n,
            "hit_at_5": sum(r["hit_at_5"] for r in rows) / n,
            "mrr_at_5": sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / n,
            "designated_evidence_precision_at_5": sum(
                r["designated_evidence_precision"] for r in rows
            )
            / n,
            "designated_evidence_recall_at_5": sum(r["designated_evidence_recall"] for r in rows)
            / n,
        }
        results[name] = rows
        print(name, json.dumps(metrics[name]), flush=True)
    baseline = metrics["dense"]
    report = {
        "backend": "local_exact_vector_reference_not_milvus_server",
        "case_count": len(cases),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot": bundle.digest,
        "metrics": metrics,
        "results": results,
        "delta_percentage_points_vs_dense": {
            name: {k: round((value - baseline[k]) * 100, 4) for k, value in metric.items()}
            for name, metric in metrics.items()
            if name != "dense"
        },
        "limitations": [
            "已知开发用例，非独立盲测。",
            "指定证据并非穷尽相关证据；precision/recall前缀designated不可省略。",
            "查询编码有缓存，各阶段耗时不能作公平性能比较。",
            "未调用生成模型。",
        ],
    }
    out = root / "evaluation/reports/retrieval-ablation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
