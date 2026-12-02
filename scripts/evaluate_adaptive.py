"""验证本机自适应问答路径；含真实模型调用并产生费用，不自动重试。"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx


# 功能：先核对API已加载新协议，再逐题运行已知开发问题，保留实际失败与用量。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    now = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / f"evaluation/reports/adaptive-live-{now}.json"
    report = {
        "purpose": "adaptive_development_live_regression_not_independent_score",
        "created_at": datetime.now(UTC).isoformat(),
        "results": [],
        "semantic_review": "pending",
        "automatic_network_retries": 0,
    }
    with httpx.Client(base_url=args.endpoint, timeout=httpx.Timeout(360, connect=10)) as client:
        schema = client.get("/openapi.json")
        schema.raise_for_status()
        fields = schema.json()["components"]["schemas"]["AskRequest"]["properties"]
        if not {"strategy", "session_id", "max_retrieval_rounds"} <= set(fields):
            raise ValueError("后端仍是旧协议，请重启后再运行，未发起生成请求")
        base = {"seller_type": "self_operated", "category": "automotive", "allow_candidates": False}
        cases = [
            ("direct", {"question": "你好", "strategy": "auto"}),
            ("single", {"question": "京东自营轮胎安装后还能无理由退货吗？", "strategy": "single"}),
            (
                "multi",
                {
                    "question": (
                        "京东自营轮胎安装后能无理由退货吗？"
                        "如果因个人原因退货，上门取件费具体扣多少钱？"
                    ),
                    "strategy": "multi",
                },
            ),
            ("followup", {"question": "那质量问题呢？", "strategy": "single"}),
            (
                "removed_flow",
                {
                    "question": "京东自营电脑售后流程图中，审核关闭后下一步是什么？",
                    "category": "computer",
                    "strategy": "multi",
                },
            ),
        ]
        session = None
        for name, data in cases:
            payload = {**base, **data}
            if name == "followup" and session:
                payload["session_id"] = session
            started = time.monotonic()
            row = {"case": name, "request": payload}
            try:
                response = client.post("/api/v1/ask", json=payload)
                row["http_status"] = response.status_code
                row["result"] = response.json()
                if response.is_success:
                    result = row["result"]
                    if name == "single":
                        session = result.get("session_id")
                    checks = {
                        "scope_admission": all(
                            s["index_admission_approved"] for s in result["sources"]
                        )
                    }
                    if name == "direct":
                        checks.update(
                            strategy=result["strategy"] == "direct",
                            zero_calls=result["llm_calls"] == 0,
                            zero_retrieval=result["retrieval_rounds"] == 0,
                        )
                    elif name == "single":
                        checks.update(
                            strategy=result["strategy"] == "single",
                            one_round=result["retrieval_rounds"] == 1,
                        )
                    elif name == "multi":
                        checks.update(
                            strategy=result["strategy"] == "multi",
                            bounded_rounds=1 <= result["retrieval_rounds"] <= 3,
                            missing_amount_not_answered_as_complete=result["status"] != "answered",
                        )
                    elif name == "followup":
                        checks.update(
                            memory_used=result["memory_used"] is True,
                            resolved_product="轮胎" in result["effective_question"],
                        )
                    else:
                        checks.update(
                            insufficient=result["status"] == "insufficient_evidence",
                            zero_calls=result["llm_calls"] == 0,
                        )
                    row["engineering_checks"] = checks
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                row["error_type"] = type(exc).__name__
            row["elapsed_seconds"] = round(time.monotonic() - started, 3)
            report["results"].append(row)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            result = row.get("result", {})
            print(
                json.dumps(
                    {
                        "case": name,
                        "http": row.get("http_status"),
                        "strategy": result.get("strategy"),
                        "rounds": result.get("retrieval_rounds"),
                        "llm_calls": result.get("llm_calls"),
                        "checks": row.get("engineering_checks"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if session:
            client.delete("/api/v1/sessions/" + session)
    report["http_success"] = sum(r.get("http_status") == 200 for r in report["results"])
    report["all_engineering_checks_passed"] = all(
        r.get("engineering_checks") and all(r["engineering_checks"].values())
        for r in report["results"]
    )
    report["reported_tokens"] = sum(
        r.get("result", {}).get("usage", {}).get("total_tokens", 0) for r in report["results"]
    )
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(output), flush=True)


if __name__ == "__main__":
    main()
