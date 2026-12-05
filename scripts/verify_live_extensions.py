"""新版服务的真实工具、MCP、政策和持久记忆验收，密钥仅由服务读取。"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx


# 功能：顺序请求本机服务，避免单进程处理锁冲突；每次结果立即保存。
def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "evaluation/reports/extensions-live.json"
    rows = []
    base = {"seller_type": "self_operated", "category": "automotive", "workflow": "langgraph"}
    report = {
        "checked_at": datetime.now(UTC).isoformat(),
        "rows": rows,
        "kind": "live_deepseek_and_local_services",
        "complete": False,
    }
    with httpx.Client(base_url="http://127.0.0.1:8002", trust_env=False, timeout=240) as http:
        # 功能：带阶段输出的真实请求，保留错误与用量，不在日志输出用户密钥。
        def ask(name, question, **options):
            start = time.perf_counter()
            print("START", name, flush=True)
            response = http.post("/api/v1/ask", json={**base, "question": question, **options})
            data = response.json()
            row = {
                "name": name,
                "question": question,
                "http_status": response.status_code,
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "result": data,
            }
            rows.append(row)
            path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                "DONE",
                name,
                response.status_code,
                data.get("status"),
                "calls",
                data.get("llm_calls"),
                flush=True,
            )
            return data

        tracking = ask("local_tracking", "查模拟订单DEMO-1001的物流", skill="order_tracking")
        refund = ask(
            "mcp_refund_preview",
            "模拟订单DEMO-1001，假设扣费100分，试算退款金额",
            skill="refund_preview",
            tool_backend="mcp",
        )
        draft = ask(
            "mcp_return_draft",
            "为模拟订单DEMO-1001生成退货草稿，原因是买错了",
            skill="return_draft",
            tool_backend="mcp",
        )
        original = ask(
            "policy_and_memory_write",
            "京东自营轮胎安装后还能无理由退货吗？",
            strategy="single",
            long_term_memory=True,
        )
        sid = original.get("session_id")
        followup = ask(
            "memory_followup",
            "那质量问题呢？",
            session_id=sid,
            strategy="single",
            long_term_memory=True,
        )
        cleared = http.delete("/api/v1/sessions/" + sid) if sid else None
        after_clear = ask("memory_after_delete", "你好", session_id=sid, long_term_memory=True)
        if sid:
            http.delete("/api/v1/sessions/" + sid)
    checks = {
        "all_http_success": all(r["http_status"] == 200 for r in rows),
        "local_tracking_called": any(
            r["tool"] == "track_demo_order" and r["result"].get("status") == "ok"
            for r in tracking.get("tool_records", [])
        ),
        "mcp_refund_correct": any(
            r["backend"] == "mcp" and r["result"].get("preview_cents") == 89800
            for r in refund.get("tool_records", [])
        ),
        "mcp_draft_unsubmitted": any(
            r["backend"] == "mcp"
            and r["result"].get("status") == "draft"
            and r["result"].get("submitted") is False
            for r in draft.get("tool_records", [])
        ),
        "policy_answered_with_sources": original.get("status") == "answered"
        and bool(original.get("sources")),
        "followup_used_durable_memory": followup.get("long_term_memory", {}).get("matched", False)
        and followup.get("memory_used", False),
        "memory_deleted": cleared is not None
        and cleared.status_code == 200
        and not after_clear.get("long_term_memory", {}).get("matched", False),
    }
    report.update(
        complete=True,
        checks=checks,
        all_checks_passed=all(checks.values()),
        limitations=["小型定向工程验收，不代表独立大规模回答准确率。"],
    )
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
