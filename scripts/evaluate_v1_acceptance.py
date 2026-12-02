"""冻结新题的单次验收：本地检索与真实HTTP回答分开记录，不自动判定语义正确。"""

import gc
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle
from scope_rag.retrieval.scope_rules import scope_matches


# 功能：加载一次本地模型评测Top-5，单独保存指定证据命中，关闭未审核候选。
def retrieval_pass(root, bundle, cases, report, output):
    from scope_rag.retrieval.embedding import BgeEncoder
    from scope_rag.retrieval.hybrid import HybridPolicySearch
    from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

    models = Path(r"C:\Users\Public\ScopeRAGModels")
    encoder = BgeEncoder(models / "bge-small-zh-v1.5-onnx")
    reranker = BgeCrossEncoder(models / "bge-reranker-base-onnx")
    store = MilvusPolicyStore(bundle)
    retriever = RerankedPolicySearch(HybridPolicySearch(store), reranker)
    try:
        store.verify()
        for case in cases:
            for cid in case["expected_ids"]:
                c = bundle.by_id[cid]
                if not c["index_admission_approved"] or not scope_matches(
                    c, case["seller_type"], case["category"]
                ):
                    raise ValueError("预期证据不属于可用范围：" + case["id"])
        for case in cases:
            started = time.monotonic()
            record = {**case, "semantic_review": "pending"}
            try:
                result = retriever.search(
                    case["question"], encoder, case["seller_type"], case["category"], 5, False
                )
                hits = result["hits"]
                rank = next(
                    (h["rank"] for h in hits if h["chunk_id"] in case["expected_ids"]), None
                )
                record["retrieval"] = {
                    "first_gold_rank_in_top5": rank,
                    "scope_and_admission_passed": all(
                        h["index_admission_approved"]
                        and scope_matches(h, case["seller_type"], case["category"])
                        for h in hits
                    ),
                    "hits": [
                        {key: h[key] for key in ("rank", "chunk_id", "text", "source_id")}
                        for h in hits
                    ],
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }
                print(case["id"] + ": retrieval rank=" + str(rank), flush=True)
            except (ValueError, OSError) as exc:
                record["retrieval_error"] = type(exc).__name__
                print(case["id"] + ": retrieval failed", flush=True)
            report["results"].append(record)
            save(output, report)
    finally:
        store.client.close()


# 功能：逐题调用实际后端，不获取密钥、不自动网络重试，保留错误和全部真实引用。
def answer_pass(report, output, endpoint):
    for record in report["results"]:
        payload = {
            k: record[k] for k in ("question", "seller_type", "category", "allow_candidates")
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.load(response)
                record["http_status"] = response.status
                record["answer_result"] = result
                record["structural_checks"] = {
                    "status_expected": result["status"] in record["expected_status"],
                    "no_candidate_material": not result.get("development_only", False),
                    "sources_admitted": all(
                        s.get("index_admission_approved") is True for s in result.get("sources", [])
                    ),
                    "snapshot_matches": result.get("collection", report["collection"])
                    == report["collection"],
                }
                print(
                    record["id"] + ": HTTP " + str(response.status) + " " + result["status"],
                    flush=True,
                )
        except urllib.error.HTTPError as exc:
            record["http_status"] = exc.code
            record["answer_error"] = exc.read().decode("utf-8", errors="replace")
            print(record["id"] + ": HTTP " + str(exc.code), flush=True)
        except (OSError, ValueError) as exc:
            record["answer_error"] = type(exc).__name__
            print(record["id"] + ": request failed", flush=True)
        record["answer_seconds"] = round(time.monotonic() - started, 3)
        save(output, report)


def save(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# 功能：绑定题集、代码和索引版本；首次测完只输出检索指标，回答质量留待逐题复核。
def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "evaluation/reports/v1-acceptance-first-run.json"
    if output.exists():
        raise ValueError("首次验收报告已存在，不覆盖；若后续调参须另立开发回归报告")
    raw = (root / "evaluation/v1-acceptance-cases.json").read_bytes()
    dataset = json.loads(raw)
    bundle = PolicyBundle(root, root / "data/vectors/policies_v2")
    if dataset["snapshot_sha256"] != bundle.digest:
        raise ValueError("冻结题集与当前快照不同，不运行")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "snapshot_sha256": bundle.digest,
        "collection": bundle.collection,
        "annotation_status": dataset["annotation_status"],
        "limitations": dataset["limitations"],
        "configuration": {
            "recall_per_branch": 20,
            "rrf_k": 60,
            "rerank_candidates": 10,
            "top_k": 5,
            "allow_candidates": False,
        },
        "code_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in (
                "src/scope_rag/generation/deepseek.py",
                "src/scope_rag/generation/answer_checks.py",
                "src/scope_rag/pipelines/qa_v2.py",
            )
        },
        "review_status": "execution_in_progress",
        "results": [],
    }
    save(output, report)
    retrieval_pass(root, bundle, dataset["cases"], report, output)
    gc.collect()
    answer_pass(report, output, "http://127.0.0.1:8002/api/v1/ask")
    positive = [r for r in report["results"] if r["expected_ids"]]
    ranks = [r.get("retrieval", {}).get("first_gold_rank_in_top5") for r in positive]
    report["retrieval_metrics"] = {
        "answerable_denominator": len(positive),
        **{
            f"hit_at_{k}": sum(rank is not None and rank <= k for rank in ranks) / len(ranks)
            for k in (1, 3, 5)
        },
        "mrr_at_5": sum(1 / rank if rank else 0 for rank in ranks) / len(ranks),
        "note": "只衡量指定证据命中，尚不等于相关证据完整率、答案正确率或外部独立成绩。",
    }
    report["execution_summary"] = {
        "cases": len(report["results"]),
        "http_200": sum(r.get("http_status") == 200 for r in report["results"]),
        "status_as_expected": sum(
            r.get("structural_checks", {}).get("status_expected", False) for r in report["results"]
        ),
        "generation_calls": sum(
            r.get("answer_result", {}).get("generation_calls", 0) for r in report["results"]
        ),
        "total_model_tokens": sum(
            r.get("answer_result", {}).get("usage", {}).get("total_tokens", 0)
            for r in report["results"]
        ),
    }
    report["review_status"] = "pending_semantic_review"
    save(output, report)
    print(json.dumps(report["execution_summary"]), flush=True)
    print(json.dumps(report["retrieval_metrics"]), flush=True)


if __name__ == "__main__":
    main()
