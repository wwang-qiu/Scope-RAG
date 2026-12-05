"""通过运行中的API采集答案，独立模型评审可选；没有评审时不填幻觉率。"""

import argparse
import getpass
import hashlib
import json
from pathlib import Path

import httpx

from scope_rag.evaluation import (
    QUALITY_PROMPT,
    AnswerReview,
    summarize_quality,
)
from scope_rag.generation.deepseek import DeepSeekClient


# 功能：在同一用例集上收集单轮与多轮答案，评审引用支持度并保留失败记录。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    parser.add_argument("--judge", action="store_true", help="会调用收费评审模型")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="只补测失败项，保留旧尝试")
    args = parser.parse_args()
    if not 1 <= args.limit <= 24:
        parser.error("limit必须为1到24")
    root = Path(__file__).resolve().parents[1]
    raw = (root / "evaluation/v1-acceptance-cases.json").read_bytes()
    cases = json.loads(raw)["cases"][: args.limit]
    judge = DeepSeekClient(getpass.getpass("评审模型密钥（隐藏输入）：")) if args.judge else None
    previous = {}
    prior_path = root / "evaluation/reports/answer-quality-comparison.json"
    if args.resume and prior_path.exists():
        prior = json.loads(prior_path.read_text("utf-8"))
        if prior["cases_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("用例集已变化，不能沿用旧结果")
        previous = {(r["strategy"], r["id"]): r for r in prior["rows"]}
    rows = []
    for strategy in ("single", "multi"):
        for case in cases:
            old = previous.get((strategy, case["id"]))
            if old and old.get("http_status") == 200 and old.get("result"):
                rows.append(old)
                print("REUSED", strategy, case["id"], flush=True)
                continue
            print("START", strategy, case["id"], flush=True)
            row = {"id": case["id"], "strategy": strategy, "review": None}
            try:
                response = httpx.post(
                    args.url + "/api/v1/ask",
                    json={
                        "question": case["question"],
                        "seller_type": case["seller_type"],
                        "category": case["category"],
                        "strategy": strategy,
                        "workflow": "langgraph",
                    },
                    timeout=240,
                    trust_env=False,
                )
                row["http_status"] = response.status_code
                if response.is_success:
                    result = response.json()
                    row["result"] = result
                    if judge:
                        review = judge.control_json(
                            "quality",
                            QUALITY_PROMPT,
                            {
                                "question": case["question"],
                                "answer": result["answer"],
                                "evidence": result["sources"],
                                "criteria": case["review_criteria"],
                            },
                            AnswerReview,
                        )
                        if any(c.quote not in result["answer"] for c in review.claims):
                            raise ValueError("评审声明不是答案原话")
                        if result["status"] == "answered" and not review.claims:
                            raise ValueError("已回答政策问题却未评审任何声明")
                        row["review"] = review.model_dump()
            except Exception as exc:
                row["error_type"] = type(exc).__name__
            if old:
                row["previous_attempts"] = [
                    *old.get("previous_attempts", []),
                    {k: v for k, v in old.items() if k != "previous_attempts"},
                ]
            rows.append(row)
            print("DONE", strategy, case["id"], row.get("http_status"), flush=True)
            (root / "evaluation/reports/answer-quality-progress.json").write_text(
                json.dumps({"rows": rows, "complete": False}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    summaries = {
        s: summarize_quality([r for r in rows if r["strategy"] == s]) for s in ("single", "multi")
    }
    deltas = {}
    for key in (
        "answer_correct_rate",
        "faithfulness_on_judged_claims",
        "unsupported_claim_rate_on_judged_claims",
    ):
        a, b = summaries["single"][key], summaries["multi"][key]
        deltas[key] = round((b - a) * 100, 4) if a is not None and b is not None else None
    out = {
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "summaries": summaries,
        "delta_percentage_points_multi_minus_single": deltas,
        "rows": rows,
        "reviewer": "model_not_human_ground_truth" if judge else "not_reviewed",
        "limitations": [
            "同一已知开发集，不是独立成绩。",
            "未知和未评审不得当成零幻觉。",
            "自动评审可能漏抽或误判声明，需人工抽查。",
        ],
    }
    path = root / "evaluation/reports/answer-quality-comparison.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
