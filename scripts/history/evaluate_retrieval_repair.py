"""同题同范围检验结构补召回；开发诊断集成绩不冒充新留出测试。"""

import hashlib
import importlib.util
import json
from pathlib import Path

from scope_rag.evaluation_support import ExactReferenceStore
from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.retrieval.contextual import ContextualPolicySearch
from scope_rag.retrieval.embedding import BgeEncoder
from scope_rag.retrieval.evidence_selection import select_evidence_candidates
from scope_rag.retrieval.hybrid import HybridPolicySearch
from scope_rag.retrieval.milvus_store import PolicyBundle
from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation/reports/retrieval_repair"


class CachedReranker:
    """同一query/document打分复用，避免对照重复运算，不改变数值或排名。"""

    def __init__(self, model):
        self.model = model
        self.manifest = model.manifest
        self.cache = {}

    def score(self, question, documents):
        """只计算尚未出现的文本对，其余复用同模型原始分数。"""
        missing = list(dict.fromkeys(d for d in documents if (question, d) not in self.cache))
        values = self.model.score(question, missing)
        for text, score in zip(missing, values, strict=True):
            self.cache[(question, text)] = score
        return [self.cache[(question, d)] for d in documents]


def scores(gold, hits):
    """三组均按知识块ID计算固定K，不把补上下文后的指标混称纯重排。"""
    ids = [h["chunk_id"] for h in hits]
    return {
        **{f"precision_at_{k}": len(set(ids[:k]) & gold) / k for k in [1, 3, 5]},
        **{f"recall_at_{k}": len(set(ids[:k]) & gold) / len(gold) for k in [1, 3, 5]},
    }


def save(name, value):
    """逐题原子保存开发诊断进度。"""
    p = OUT / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    t.replace(p)


def main():
    """比较纯向量、原重排10候选、新20候选+章节限定，并检验最终证据覆盖。"""
    assert not (OUT / "retrieval.json").exists(), "不覆盖已有成绩"
    spec = importlib.util.spec_from_file_location(
        "baseline_selection", OUT / "baseline_selection.py"
    )
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    bundle = PolicyBundle(ROOT, ROOT / "data/vectors/policies")
    models = Path(r"C:\Users\Public\ScopeRAGModels")
    encoder = BgeEncoder(models / "bge-small-zh-v1.5-onnx")
    scorer = CachedReranker(BgeCrossEncoder(models / "bge-reranker-base-onnx"))
    dense = ExactReferenceStore(bundle)
    hybrid = HybridPolicySearch(dense)
    before = RerankedPolicySearch(hybrid, scorer, candidate_k=10)
    after = ContextualPolicySearch(RerankedPolicySearch(hybrid, scorer, candidate_k=20))
    raw = (ROOT / "evaluation/comparison100-cases.json").read_bytes()
    cases = [c for c in json.loads(raw)["cases"] if c["answerable"]]
    report = {
        "complete": False,
        "rows": [],
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "development_set": True,
        "methods": {
            "dense": "dense top5",
            "before": "rerank10->5, old selection",
            "after": "rerank20->5 + structural qualifiers + low-score verification",
        },
        "limits": "已用于错误分析的开发集；需要新题冻结评测；结构排序不冒充纯重排得分。",
    }
    packages = {}
    for c in cases:
        print("REPAIR", c["id"], flush=True)
        args = (c["question"], encoder, c["seller_type"], c["category"], 5, False)
        results = {
            "dense": dense.search(*args),
            "before": before.search(*args),
            "after": after.search(*args),
        }
        gold = set(c["relevant_ids"])
        row = {"id": c["id"], "systems": {}}
        packages[c["id"]] = {}
        for name, result in results.items():
            row["systems"][name] = {
                "ids": [h["chunk_id"] for h in result["hits"]],
                **scores(gold, result["hits"]),
            }
            if name == "dense":
                continue
            selected = (
                old.select_evidence_candidates if name == "before" else select_evidence_candidates
            )(result, question=c["question"])
            package = assemble_policy_evidence(
                selected,
                bundle,
                ROOT,
                seller_type=c["seller_type"],
                category=c["category"],
                count_tokens=lambda t: len(encoder.tokenizer.encode(t).ids),
            )
            ids = {e["chunk_id"] for e in package["evidence"]}
            row["systems"][name].update(
                final_precision=len(ids & gold) / len(ids) if ids else 0,
                final_recall=len(ids & gold) / len(gold),
                final_count=len(ids),
                section_context=result.get("section_context"),
                selection=selected.get("evidence_selection"),
            )
            packages[c["id"]][name] = package
        report["rows"].append(row)
        save("progress.json", report)
    keys = ["precision_at_1", "precision_at_3", "recall_at_3", "recall_at_5"]
    report["metrics"] = {
        name: {
            k: sum(r["systems"][name][k] for r in report["rows"]) / len(cases)
            for k in keys
            + (["final_precision", "final_recall", "final_count"] if name != "dense" else [])
        }
        for name in ["dense", "before", "after"]
    }
    report["source_hashes"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "src").rglob("*.py"))
    }
    report["complete"] = True
    save("evidence-packages.json", packages)
    save("retrieval.json", report)
    print(json.dumps(report["metrics"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
