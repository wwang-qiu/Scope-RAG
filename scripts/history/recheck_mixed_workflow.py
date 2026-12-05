"""只复测混合任务的政策子问题隔离，不重复运行已通过的物流追问。"""

import json
from pathlib import Path

import httpx


# 功能：真实请求一个MCP加政策的混合问题，检查任务完成和最终文本一致性。
def main():
    root = Path(__file__).resolve().parents[2]
    response = httpx.post(
        "http://127.0.0.1:8002/api/v1/ask",
        json={
            "question": "查DEMO-1001的物流，并判断是否支持无理由退货",
            "seller_type": "self_operated",
            "category": "automotive",
            "workflow": "langgraph",
            "tool_backend": "mcp",
            "strategy": "single",
        },
        timeout=240,
        trust_env=False,
    )
    result = response.json()
    text = result.get("answer", "")
    checks = {
        "http_success": response.status_code == 200,
        "complete": result.get("completion_status") == "complete",
        "policy_subquestion_isolated": bool(result.get("policy_question"))
        and "物流" not in result["policy_question"],
        "logistics_completed": any(
            t["task"] == "track_demo_order" and t["status"] == "completed"
            for t in result.get("task_results", [])
        ),
        "policy_has_sources": bool(result.get("sources")),
        "no_false_logistics_gap": not any(
            p in text
            for p in ("未提供订单DEMO-1001的物流", "未提供DEMO-1001的物流", "无法查询物流")
        ),
        "installed_fact_preserved": any(f["installed"] for f in result.get("case_facts", [])),
    }
    report = {
        "http_status": response.status_code,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "result": result,
        "note": "单题定向复测，保留此前混合输出冲突，不作为独立质量成绩。",
    }
    path = root / "evaluation/reports/workflow-connections-recheck.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result.get("session_id"):
        httpx.delete(
            "http://127.0.0.1:8002/api/v1/sessions/" + result["session_id"],
            timeout=10,
            trust_env=False,
        )
    print(json.dumps({"checks": checks, "answer": text}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
