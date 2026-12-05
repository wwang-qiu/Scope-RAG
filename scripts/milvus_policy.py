"""Milvus候选政策库命令：导入、核对、检索和最小集成验证。"""

import argparse
import json
from pathlib import Path

import httpx
import numpy as np

from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle


# 功能：验证预期轮胎证据、范围隔离、默认审核隔离及数据库与精确基线的一致性。
def smoke(store, encoder):
    b = store.bundle
    question = "京东自营轮胎安装后，还能无理由退货吗？"
    matches = [
        c["chunk_id"]
        for c in b.chunks
        if c["source_id"] == "jd_automotive_aftersale"
        and "轮胎" in c["text"]
        and "不支持无理由退货" in c["text"]
    ]
    if len(matches) != 1:
        raise ValueError("轮胎限制条款缺失或不唯一，请核对当前材料")
    expected = matches[0]
    result = store.search(question, encoder, "self_operated", "automotive", allow_candidates=True)
    ids = [h["chunk_id"] for h in result["hits"]]
    vector = encoder.encode([question], is_query=True)[0]
    allowed = [
        i
        for i, c in enumerate(b.chunks)
        if c["scope"].get("seller_type") == "self_operated"
        and c["scope"].get("product_category") == "automotive"
    ]
    scores = b.vectors[allowed] @ vector
    full_order = [b.chunks[allowed[int(p)]]["chunk_id"] for p in np.argsort(-scores, kind="stable")]
    positions = np.argsort(-scores, kind="stable")[:3]
    baseline_ids = [b.chunks[allowed[int(p)]]["chunk_id"] for p in positions]
    # 容许浮点微差造成同分顺序变化，但不容许召回分数或证据集合错误。
    baseline_match = set(ids) == set(baseline_ids) and np.allclose(
        [h["score"] for h in result["hits"]], np.sort(scores)[::-1][:3], atol=1e-5
    )
    approved = store.search(question, encoder, "self_operated", "automotive")
    empty = store.search(question, encoder, "no_such_seller", "automotive", allow_candidates=True)
    repeated = store.search(question, encoder, "self_operated", "automotive", allow_candidates=True)
    checks = {
        "expected_evidence_in_top3": expected in ids,
        "exact_numpy_baseline": bool(baseline_match),
        "candidate_scope_isolation": all(
            h["scope"]["product_category"] == "automotive" for h in result["hits"]
        ),
        "approval_filter_blocks_pending": all(
            b.by_id[h["chunk_id"]]["index_admission_approved"] for h in approved["hits"]
        ),
        "unknown_scope_returns_empty": not empty["hits"],
        "repeat_query_consistent": ids == [h["chunk_id"] for h in repeated["hits"]],
    }
    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "question": question,
        "expected_chunk_id": expected,
        "expected_rank": full_order.index(expected) + 1 if expected in full_order else None,
        "engineering_checks_passed": all(
            value for key, value in checks.items() if key != "expected_evidence_in_top3"
        ),
        "collection": store.collection,
        "hits": [
            {key: h[key] for key in ("rank", "score", "chunk_id", "text")} for h in result["hits"]
        ],
        "note": "单问题集成检查，不是完整检索评测或召回率结论。",
    }
    return report


# 功能：命令行问答复用已启动的API，和网页共用路由、会话、预算及引用检查。
def ask_api(args, transport=None):
    payload = {
        "question": args.question,
        "seller_type": args.seller_type,
        "category": args.category,
        "allow_candidates": args.allow_candidates,
        "strategy": args.strategy,
        "max_retrieval_rounds": args.max_retrieval_rounds,
        "session_id": args.session_id,
    }
    with httpx.Client(timeout=httpx.Timeout(360, connect=10), transport=transport) as client:
        response = client.post("http://127.0.0.1:8002/api/v1/ask", json=payload)
    if not response.is_success:
        try:
            detail = response.json().get("detail", "问答服务拒绝请求")
        except ValueError:
            detail = "后端响应格式异常"
        raise ValueError(f"HTTP {response.status_code}：{detail}")
    return response.json()


# 功能：统一执行全量知识库导入、验证、检索、证据组装与问答。
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["import", "verify", "search", "evidence", "ask", "smoke"]
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument("--uri", default="http://127.0.0.1:19530")
    parser.add_argument("--bundle", type=Path, default=root / "data/vectors/policies")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"),
    )
    parser.add_argument("--seller-type")
    parser.add_argument("--category")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--allow-candidates", action="store_true")
    parser.add_argument("--method", choices=["dense", "hybrid", "rerank"])
    parser.add_argument("--strategy", choices=["auto", "single", "multi"], default="auto")
    parser.add_argument("--max-retrieval-rounds", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--session-id", help="沿用API返回的会话编号以继续追问")
    parser.add_argument(
        "--reranker-dir",
        type=Path,
        default=Path(r"C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx"),
    )
    args = parser.parse_args()
    if args.command == "ask":
        if not args.question or not args.seller_type or not args.category:
            parser.error("ask需要问题、--seller-type和--category")
        if args.method or args.top_k is not None:
            parser.error("ask由自适应流程控制检索；基线参数请用于search/evidence命令")
        try:
            print(json.dumps(ask_api(args), ensure_ascii=False, indent=2))
        except (ValueError, httpx.HTTPError):
            parser.exit(1, "问答服务未完成，请确认8002后端已启动并检查服务错误提示。\n")
        return
    method = args.method or ("rerank" if args.command == "ask" else "dense")
    top_k = args.top_k if args.top_k is not None else (5 if args.command == "ask" else 3)
    store = MilvusPolicyStore(PolicyBundle(root, args.bundle), args.uri)
    try:
        if args.command == "import":
            result = store.ingest()
        elif args.command == "verify":
            store.verify()
            result = {"status": "verified", "collection": store.collection}
        else:
            encoder = BgeEncoder(args.model_dir)
            if args.command == "smoke":
                result = smoke(store, encoder)
                path = root / "evaluation/reports/milvus-smoke.json"
                path.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            else:
                if not args.question or not args.seller_type or not args.category:
                    parser.error("search需要问题、--seller-type和--category")
                retriever = store
                if method in {"hybrid", "rerank"}:
                    from scope_rag.retrieval.hybrid import HybridPolicySearch

                    retriever = HybridPolicySearch(store)
                if method == "rerank":
                    from scope_rag.retrieval.contextual import ContextualPolicySearch
                    from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

                    retriever = ContextualPolicySearch(
                        RerankedPolicySearch(
                            retriever, BgeCrossEncoder(args.reranker_dir), candidate_k=20
                        )
                    )
                result = retriever.search(
                    args.question,
                    encoder,
                    args.seller_type,
                    args.category,
                    top_k,
                    args.allow_candidates,
                )
                if args.command == "evidence":
                    from scope_rag.generation.evidence import assemble_policy_evidence

                    result = assemble_policy_evidence(
                        result,
                        store.bundle,
                        root,
                        seller_type=args.seller_type,
                        category=args.category,
                        allow_candidates=args.allow_candidates,
                        count_tokens=lambda text: len(encoder.tokenizer.encode(text).ids),
                    )
                    if args.command == "evidence":
                        path = root / "evaluation/reports/evidence-preview.json"
                        path.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("status") == "failed":
            raise SystemExit(1)
    except (ValueError, OSError, EOFError) as exc:
        parser.exit(1, f"流程未完成：{exc}\n")
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
