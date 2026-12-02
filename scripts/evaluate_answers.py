"""运行固定生成回归题，保存实际回答和人工核对项，不自动宣称语义正确。"""

import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path

from scope_rag.generation.deepseek import SYSTEM_PROMPT, DeepSeekClient
from scope_rag.generation.evidence_v2 import assemble_policy_evidence
from scope_rag.pipelines.qa_v2 import answer_from_evidence
from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.hybrid import HybridPolicySearch
from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle
from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch


# 功能：逐题调用现有检索和生成流程，独立保留错误、引用与待人工复核清单。
def run_cases(cases, store, retriever, encoder, root, model, allow_candidates):
    records = []
    client = None
    for case in cases:
        try:
            result = retriever.search(
                case["question"],
                encoder,
                case["seller_type"],
                case["category"],
                5,
                allow_candidates,
            )
            package = assemble_policy_evidence(
                result,
                store.bundle,
                root,
                seller_type=case["seller_type"],
                category=case["category"],
                allow_candidates=allow_candidates,
                count_tokens=lambda text: len(encoder.tokenizer.encode(text).ids),
            )
            if package.get("evidence") and client is None:
                key = os.getenv("DEEPSEEK_API_KEY", "").strip()
                if not key:
                    key = getpass.getpass(
                        "请输入DeepSeek API Key（本次批量仅输入一次，输入不显示）："
                    ).strip()
                client = DeepSeekClient(key, model=model)
            answer = answer_from_evidence(
                case["question"], package, client, allow_candidates=allow_candidates
            )
            record = {
                **case,
                "result": answer,
                "review_status": "pending_human_review",
                "retrieved_evidence_ids": [e["chunk_id"] for e in package["evidence"]],
            }
            print(f"{case['id']}: {answer['status']}，答案质量待人工核对", flush=True)
        except (ValueError, OSError) as exc:
            record = {**case, "error": str(exc), "review_status": "execution_failed"}
            print(f"{case['id']}: 执行失败：{exc}", flush=True)
        records.append(record)
    return records


# 功能：运行最多3题真实API回归，Key只保留在内存，报告不含密钥或完整请求头。
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="http://127.0.0.1:19530")
    parser.add_argument("--limit", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--allow-candidates", action="store_true")
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
    args = parser.parse_args()
    raw = (root / "evaluation/answer-quality-cases.json").read_bytes()
    cases = json.loads(raw)["cases"][: args.limit]
    bundle = PolicyBundle(root, root / "data/vectors/policies_v2")
    store = MilvusPolicyStore(bundle, args.uri)
    try:
        store.verify()
        encoder = BgeEncoder(Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"))
        reranker = BgeCrossEncoder(Path(r"C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx"))
        retriever = RerankedPolicySearch(HybridPolicySearch(store), reranker)
        records = run_cases(
            cases, store, retriever, encoder, root, args.model, args.allow_candidates
        )
        report = {
            "status": "pending_human_review",
            "model": args.model,
            "cases_sha256": hashlib.sha256(raw).hexdigest(),
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "bundle_manifest_sha256": bundle.digest,
            "note": "仅验证请求及引用结构；执行成功不等于语义正确，不计算自动准确率。",
            "results": records,
        }
        output = root / "evaluation/reports/answer-quality.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("报告：" + str(output), flush=True)
        if any("error" in r for r in records):
            raise SystemExit(1)
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
