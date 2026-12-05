"""仅复测真实质量对照发现的共享周期限定，不覆盖初次评测结果。"""

import hashlib
import json
from pathlib import Path

import httpx

from scope_rag.generation.answer_checks import answer_issues
from scope_rag.generation.client import ModelAnswer


# 功能：请求同一道多轮问题，并对照原文检查周期、共享物流限定和可延长条件。
def main():
    root = Path(__file__).resolve().parents[2]
    response = httpx.post(
        "http://127.0.0.1:8002/api/v1/ask",
        json={
            "question": "汽车用品由京东代送厂家检测和维修，分别多久？运输时间也算在内吗？",
            "seller_type": "self_operated",
            "category": "automotive",
            "strategy": "multi",
            "workflow": "langgraph",
        },
        timeout=240,
        trust_env=False,
    )
    result = response.json()
    text = result.get("answer", "")
    sources = result.get("sources", [])
    citations = [s["citation_id"] for s in sources]
    issues = (
        answer_issues(
            ModelAnswer(status=result["status"], answer=text, citations=citations),
            text,
            sources,
            [],
        )
        if response.is_success
        else ["http_failed"]
    )
    checks = {
        "http_success": response.status_code == 200,
        "answered": result.get("status") == "answered",
        "inspection_period": "7" in text and "15" in text,
        "repair_period": "30" in text,
        "shared_qualifier_explicit": not any(
            "共享" in issue or "两者均" in issue for issue in issues
        )
        and "不含物流" in text,
        "extension_qualifier": "延长" in text,
        "sources_present": bool(sources),
    }
    report = {
        "purpose": "targeted_live_shared_timing_regression",
        "http_status": response.status_code,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "issues": issues,
        "answer_check_code_sha256": hashlib.sha256(
            (root / "src/scope_rag/generation/answer_checks.py").read_bytes()
        ).hexdigest(),
        "result": result,
        "note": "定点开发回归，未重跑全部题集，不覆盖修正前结果。",
    }
    path = root / "evaluation/reports/shared-timing-recheck.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"checks": checks, "answer": text, "llm_calls": result.get("llm_calls")},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
