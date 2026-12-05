"""真实本地资料的关联开关对照；固定漏召回场景，不宣称端到端准确率。"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.retrieval.policy_relations import load_relations


# 功能：固定只命中通用条款的场景，用当前原文和实际BGE分词器核验关联补充。
def main():
    root = Path(__file__).resolve().parents[1]
    chunks_path = root / "data/processed/chunks/chunks.json"
    parents_path = root / "data/processed/chunks/parents.json"
    chunks = json.loads(chunks_path.read_text("utf-8"))["chunks"]
    parents = json.loads(parents_path.read_text("utf-8"))["parents"]
    bundle = SimpleNamespace(
        by_id={c["chunk_id"]: c for c in chunks},
        parents={p["parent_id"]: p for p in parents},
    )
    tokenizer_path = Path("C:/Users/Public/ScopeRAGModels/bge-small-zh-v1.5-onnx/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    groups = {}
    for relation in load_relations():
        groups.setdefault(relation["anchor"]["chunk_id"], set()).add(
            relation["target"]["chunk_id"]
        )
    cases = []
    for cid, required in groups.items():
        anchor = bundle.by_id[cid]
        scope = anchor["scope"]
        options = {
            "seller_type": scope["seller_type"], "category": scope["product_category"],
            "count_tokens": lambda text: len(tokenizer.encode(text).ids),
        }
        hit = {"hits": [anchor]}
        baseline = assemble_policy_evidence(hit, bundle, root, expand_relations=False, **options)
        expanded = assemble_policy_evidence(hit, bundle, root, **options)
        before = {e["chunk_id"] for e in baseline["evidence"]}
        after = {e["chunk_id"] for e in expanded["evidence"]}
        cases.append({
            "anchor_id": cid, "source_id": anchor["source_id"], "anchor_text": anchor["text"],
            "required_target_ids": sorted(required), "baseline_ids": sorted(before),
            "expanded_ids": sorted(after), "baseline_required_present": len(required & before),
            "expanded_required_present": len(required & after),
            "all_registered_conditions_present": cid in after and required <= after,
            "trace": expanded["policy_relation_expansion"], "budget": expanded["budget"],
            "skipped": expanded["skipped"],
        })
    report = {
        "checked_at": datetime.now(UTC).isoformat(),
        "kind": "controlled_missing_condition_injection_real_local_corpus",
        "chunks_sha256": hashlib.sha256(chunks_path.read_bytes()).hexdigest(),
        "case_count": len(cases), "model_calls": 0,
        "all_cases_passed": all(c["all_registered_conditions_present"] for c in cases),
        "limitations": [
            "由已登记关系构造的定向漏召回场景，不是独立盲测。",
            "未运行真实召回或生成，不代表检索命中率、答案准确率或幻觉率提升。",
            "仅核验当前八条显式关联，不保证政策条件和例外完整。",
        ],
        "cases": cases,
    }
    out = root / "evaluation/reports/policy-relations.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("case_count", "model_calls", "all_cases_passed")}))
    if not report["all_cases_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
