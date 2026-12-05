"""同一原始候选对比固定5与动态种子，均经过完整证据校验/关系闭包。"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from scope_rag.evaluation_support import ExactReferenceStore
from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.evidence_selection import select_evidence_candidates
from scope_rag.retrieval.hybrid import HybridPolicySearch
from scope_rag.retrieval.milvus_store import PolicyBundle
from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

root = Path(__file__).resolve().parents[2]
out = (
    root
    / "evaluation/reports"
    / (
        sys.argv[1]
        if len(sys.argv) > 1
        else "dynamic-evidence-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ".json"
    )
)
assert not out.exists()
cases = json.loads((root / "evaluation/evidence-selection-cases.json").read_text(encoding="utf-8"))[
    "cases"
]
bundle = PolicyBundle(root, root / "data/vectors/policies")
encoder = BgeEncoder(Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx"))
retriever = RerankedPolicySearch(
    HybridPolicySearch(ExactReferenceStore(bundle)),
    BgeCrossEncoder(Path(r"C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx")),
)
rows = []
for case in cases:
    result = retriever.search(
        case["question"], encoder, case["seller_type"], case["category"], 5, False
    )
    gold = {j["chunk_id"] for j in case["judgments"] if j["relevance"]}
    row = {
        "id": case["id"],
        "raw_scores": [
            {"id": h["chunk_id"], "score": h["score"], "relevant": h["chunk_id"] in gold}
            for h in result["hits"]
        ],
    }
    for name, chosen in [
        ("fixed5", result),
        ("dynamic", select_evidence_candidates(result, question=case["question"])),
    ]:
        package = assemble_policy_evidence(
            chosen,
            bundle,
            root,
            seller_type=case["seller_type"],
            category=case["category"],
            count_tokens=lambda t: len(encoder.tokenizer.encode(t).ids),
        )
        ids = {e["chunk_id"] for e in package["evidence"]}
        row[name] = {
            "ids": sorted(ids),
            "precision": len(ids & gold) / len(ids) if ids else 0,
            "recall": len(ids & gold) / len(gold),
            "count": len(ids),
            "parents": len(package["parents"]),
            "relation_trace": package["policy_relation_expansion"],
            "selection": chosen.get("evidence_selection"),
        }
    rows.append(row)
    print(
        case["id"],
        row["fixed5"]["count"],
        row["dynamic"]["count"],
        row["fixed5"]["recall"],
        row["dynamic"]["recall"],
        flush=True,
    )
metrics = {
    name: {
        m: sum(r[name][m] for r in rows) / len(rows)
        for m in ["precision", "recall", "count", "parents"]
    }
    for name in ["fixed5", "dynamic"]
}
report = {
    "dataset": "12 known development cases; not new independent validation",
    "selection_config": {"min_logit": 0.0, "max_gap": 3.0},
    "metric_stage": "final validated evidence after parent/exception closure, not Precision@5",
    "metrics": metrics,
    "rows": rows,
    "generation_calls": 0,
    "safe_to_enable_on_this_set": all(
        r["dynamic"]["recall"] >= r["fixed5"]["recall"] for r in rows
    ),
    "limitations": [
        "12题已知开发集，阈值未经外部校准。",
        "必须同时观察父上下文、例外和逐题召回，不能只比较平均精确率。",
    ],
}
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(metrics), flush=True)
print("ENABLE_GATE", report["safe_to_enable_on_this_set"], flush=True)
