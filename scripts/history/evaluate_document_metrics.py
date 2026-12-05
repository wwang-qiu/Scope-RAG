"""按来源文档去重后测P@1/R@3；保留块级结果并检查文档指标退化。"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


# 功能：保留首次出现顺序，按明确source_id合并同一原始文档，不截取哈希猜文档名。
def unique_documents(chunk_ids, chunk_to_source):
    return list(dict.fromkeys(chunk_to_source[cid] for cid in chunk_ids))


# 功能：使用已保存的真实检索排名复算文档级指标，不重跑模型或覆盖旧口径。
def main():
    root = Path(__file__).resolve().parents[2]
    qrels_path = root / "evaluation/evidence-selection-cases.json"
    ranking_path = root / "evaluation/reports/pr-faithfulness-20261204/retrieval-results.json"
    chunks = json.loads((root / "data/processed/chunks/chunks.json").read_text("utf-8"))["chunks"]
    sources = {c["chunk_id"]: c["source_id"] for c in chunks}
    qrels = json.loads(qrels_path.read_text("utf-8"))
    saved = json.loads(ranking_path.read_text("utf-8"))
    assert saved["qrels_sha256"] == hashlib.sha256(qrels_path.read_bytes()).hexdigest()
    cases = {c["id"]: c for c in qrels["cases"]}
    report = {
        "metric_unit": "source_document",
        "precision_k": 1,
        "recall_k": 3,
        "deduplication": "source_id, keep first rank; deduplicate before cutoff",
        "precision_denominator": "number of returned unique documents within top1, empty = 0",
        "input": "reuse actual saved top5 chunk rankings; no new retrieval/model calls",
        "qrels_sha256": hashlib.sha256(qrels_path.read_bytes()).hexdigest(),
        "ranking_sha256": hashlib.sha256(ranking_path.read_bytes()).hexdigest(),
        "case_count": len(cases),
        "metrics": {},
        "rows": {},
        "chunk_level_comparison": {},
    }
    for name, rows in saved["rows"].items():
        converted = []
        for row in rows:
            case = cases[row["id"]]
            gold = {j["source_id"] for j in case["judgments"] if j["relevance"]}
            documents = unique_documents(row["retrieved_ids"], sources)
            eligible = {j["source_id"] for j in case["judgments"]}
            converted.append(
                {
                    "id": row["id"],
                    "gold_documents": sorted(gold),
                    "ranked_documents": documents,
                    "eligible_documents": sorted(eligible),
                    "precision_at_1": float(bool(documents) and documents[0] in gold),
                    "recall_at_3": len(set(documents[:3]) & gold) / len(gold),
                    "non_discriminative_scope": eligible == gold and len(eligible) == 1,
                }
            )
        report["rows"][name] = converted
        report["metrics"][name] = {
            metric: sum(r[metric] for r in converted) / len(converted)
            for metric in ["precision_at_1", "recall_at_3"]
        }
        report["chunk_level_comparison"][name] = {
            key: saved["metrics"][name][key] for key in ["precision_at_1", "recall_at_3"]
        }
    report["all_case_scopes_have_only_one_relevant_document"] = all(
        r["non_discriminative_scope"] for r in report["rows"]["dense"]
    )
    report["limitations"] = [
        "助手标注的12题开发集，非独立盲测。",
        "每题经过商家品类过滤后只有一篇来源，任意命中块都来自正确文档；文档满分不能说明命中了正确条款。",
        "仅对齐指标层级和K，不把参考项目的数据集、检索配置或成绩迁移过来。",
        "复用本项目已有Top5排名，重排候选仍为10，不声称复现参考项目8候选配置。",
    ]
    target = (
        root
        / "evaluation/reports"
        / ("document-metrics-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ".json")
    )
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(target),
                "document_metrics": report["metrics"],
                "chunk_metrics": report["chunk_level_comparison"],
                "non_discriminative": report["all_case_scopes_have_only_one_relevant_document"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
