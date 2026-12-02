"""固定开发问题集上的Milvus纯向量召回基线，不生成答案。"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle


# 功能：验证预期证据存在且在测试范围内，固定Top-10检索并统计指定证据命中。
def evaluate(store, encoder, cases):
    ids = [case["id"] for case in cases]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("用例为空或编号重复")
    for case in cases:
        if not case["expected_ids"]:
            raise ValueError("当前评测只接受带证据标注的可回答样例")
        for cid in case["expected_ids"]:
            chunk = store.bundle.by_id[cid]
            if (
                chunk["scope"].get("seller_type") != case["seller_type"]
                or chunk["scope"].get("product_category") != case["category"]
            ):
                raise ValueError("预期证据不在用例范围内")
    results = []
    for case in cases:
        start = time.perf_counter()
        response = store.search(
            case["question"],
            encoder,
            case["seller_type"],
            case["category"],
            top_k=10,
            allow_candidates=True,
        )
        elapsed = time.perf_counter() - start
        rank = next(
            (h["rank"] for h in response["hits"] if h["chunk_id"] in case["expected_ids"]), None
        )
        results.append(
            {
                **case,
                "first_expected_rank_within_top10": rank,
                "hit_at_1": rank is not None and rank <= 1,
                "hit_at_3": rank is not None and rank <= 3,
                "hit_at_10": rank is not None,
                "query_encoding_and_search_seconds": round(elapsed, 4),
                "hits": [
                    {
                        key: h[key]
                        for key in (
                            "rank",
                            "score",
                            "chunk_id",
                            "text",
                            "retrieval_branches",
                            "pre_rerank_rank",
                            "rrf_score",
                            "score_type",
                        )
                        if key in h
                    }
                    for h in response["hits"]
                ],
            }
        )
        print(f"{case['id']}: expected rank within top10 = {rank}", flush=True)
    count = len(results)
    metrics = {f"hit_at_{k}": sum(r[f"hit_at_{k}"] for r in results) / count for k in (1, 3, 10)}
    metrics["hit_at_5"] = (
        sum(
            r["first_expected_rank_within_top10"] is not None
            and r["first_expected_rank_within_top10"] <= 5
            for r in results
        )
        / count
    )
    metrics["mrr_at_10"] = (
        sum(
            1 / r["first_expected_rank_within_top10"]
            if r["first_expected_rank_within_top10"]
            else 0
            for r in results
        )
        / count
    )
    return {
        "status": "baseline_measured",
        "method": "dense_bge_flat_cosine",
        "collection": store.collection,
        "bundle_manifest_sha256": store.bundle.digest,
        "case_count": count,
        "metrics": metrics,
        "results": results,
        "limitations": [
            "助手标注待复核的小型开发回归集，不是独立测试集。",
            "只衡量指定证据命中，未穷尽相关证据，不命名为Recall。",
            "显式启用未审核候选，仅评测检索，不代表政策有效或答案正确。",
            "本批为明确品类的正文和局部流程，尚未覆盖表格、范围澄清和拒答。",
        ],
    }


# 功能：加载现有模型和数据库，保存一次可复现的基线报告，不调整检索参数。
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="http://127.0.0.1:19530")
    parser.add_argument("--method", choices=["dense", "hybrid", "rerank"], default="dense")
    parser.add_argument(
        "--reranker-dir",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx"),
    )
    args = parser.parse_args()
    case_raw = (root / "evaluation/retrieval-cases.json").read_bytes()
    dataset = json.loads(case_raw)
    bundle = PolicyBundle(root, root / "data/vectors/policies_v2")
    encoder = BgeEncoder(Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"))
    store = MilvusPolicyStore(bundle, args.uri)
    try:
        store.verify()
        retriever = store
        if args.method in {"hybrid", "rerank"}:
            from scope_rag.retrieval.hybrid import HybridPolicySearch

            retriever = HybridPolicySearch(store)
        if args.method == "rerank":
            from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

            retriever = RerankedPolicySearch(retriever, BgeCrossEncoder(args.reranker_dir))
        report = evaluate(retriever, encoder, dataset["cases"])
        if args.method == "hybrid":
            report["method"] = "bm25_dense_rrf"
            report["config"] = {"recall_per_branch": 20, "rrf_k": 60, "reranker": None}
        if args.method == "rerank":
            report["method"] = "bm25_dense_rrf_cross_encoder"
            report["config"] = {
                "recall_per_branch": 20,
                "rrf_k": 60,
                "rerank_candidate_k": 10,
                "reranker": retriever.reranker.manifest,
                "rerank_input": "question_pair_retrieval_text",
            }
        report["cases_sha256"] = hashlib.sha256(case_raw).hexdigest()
        report["annotation_status"] = dataset["annotation_status"]
        filename = {
            "dense": "retrieval-baseline.json",
            "hybrid": "retrieval-hybrid.json",
            "rerank": "retrieval-rerank.json",
        }[args.method]
        output = root / "evaluation/reports" / filename
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["metrics"], ensure_ascii=False))
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
