"""真实服务只验收模块衔接：追问、混合任务、订单条件与部分完成。"""

import json
from pathlib import Path

import httpx


# 功能：顺序请求三个组合场景，保留每个请求结果，不自动重试或覆盖旧验收报告。
def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "evaluation/reports/workflow-connections-live.json"
    rows = []
    base = {"seller_type": "self_operated", "category": "automotive", "workflow": "langgraph"}
    with httpx.Client(base_url="http://127.0.0.1:8002", trust_env=False, timeout=240) as http:
        # 功能：逐项保存真实接口结果，便于区分HTTP故障与子任务未完成。
        def ask(name, question, **kwargs):
            print("START", name, flush=True)
            response = http.post("/api/v1/ask", json={**base, "question": question, **kwargs})
            data = response.json()
            rows.append({"name": name, "http_status": response.status_code, "result": data})
            path.write_text(
                json.dumps({"complete": False, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print("DONE", name, response.status_code, data.get("completion_status"), flush=True)
            return data

        first = ask("tracking_first", "查模拟订单DEMO-1001物流")
        follow = ask("tracking_followup", "那物流到哪了？", session_id=first.get("session_id"))
        mixed = ask(
            "tracking_and_policy",
            "查DEMO-1001的物流，并判断是否支持无理由退货",
            tool_backend="mcp",
            strategy="single",
        )
        partial = ask(
            "one_order_missing",
            "查DEMO-1001和DEMO-9999物流，并说明无理由退货政策",
            strategy="single",
        )
        for row in rows:
            sid = row["result"].get("session_id")
            if sid:
                http.delete("/api/v1/sessions/" + sid)
    checks = {
        "new_request_plan_loaded": all("request_plan" in r["result"] for r in rows),
        "all_http_success": all(r["http_status"] == 200 for r in rows),
        "followup_continues_tools": follow.get("memory_used", False)
        and any(
            t["task"] == "track_demo_order" and t["status"] == "completed"
            for t in follow.get("task_results", [])
        ),
        "mixed_executed_policy": "policy_qa" in mixed.get("workflow_trace", [])
        and bool(mixed.get("sources")),
        "mixed_no_false_logistics_gap": not any(
            phrase in mixed.get("answer", "")
            for phrase in ("未提供订单DEMO-1001的物流", "未提供DEMO-1001的物流", "无法查询物流")
        ),
        "mixed_has_installed_fact": any(
            f["order_id"] == "DEMO-1001" and f["installed"] for f in mixed.get("case_facts", [])
        ),
        "missing_order_not_all_answered": partial.get("completion_status") == "partial"
        and partial.get("status") != "answered",
    }
    report = {
        "complete": True,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "rows": rows,
        "note": "真实小型组合场景验收，未作独立质量或并发结论。",
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
