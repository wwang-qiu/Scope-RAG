"""通过网页代理执行验收，保留实际响应，不自动判定语义正确。"""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path


# 功能：运行现有三道质量题、第三方范围题和默认审核隔离题，不读取密钥。
def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["basic", "images", "reviewed", "fixes"], default="basic"
    )
    parser.add_argument("--case-id", help="只运行该编号，避免无关模型调用")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002/api/v1/ask")
    args = parser.parse_args()
    cases_path = root / "evaluation/answer-quality-cases.json"
    raw = cases_path.read_bytes()
    cases = json.loads(raw)["cases"]
    cases = [{**case, "allow_candidates": True} for case in cases]
    cases.extend(
        [
            {
                "id": "W04",
                "question": cases[0]["question"],
                "seller_type": "third_party",
                "category": "automotive",
                "allow_candidates": True,
                "review_checklist": [
                    "问题提到自营但筛选第三方，不应套用自营证据；无证据或澄清均可。"
                ],
            },
            {
                "id": "W05",
                "question": cases[0]["question"],
                "seller_type": "self_operated",
                "category": "automotive",
                "allow_candidates": False,
                "review_checklist": ["当前无已批准材料，应返回证据不足且没有来源。"],
            },
        ]
    )
    quality_cases = cases[:3]
    if args.suite in {"images", "reviewed", "fixes"}:
        cases = [
            {
                "id": "I01",
                "question": "京东自营电脑售后流程图中，审核关闭后下一步是什么？",
                "seller_type": "self_operated",
                "category": "computer",
                "allow_candidates": True,
                "review_checklist": [
                    "电脑流程图已按用户要求删除；应返回证据不足、无引用、generation_calls=0，不评价官方原图。"
                ],
            },
            {
                "id": "I02",
                "question": "京东自营电脑售后流程图中，上门取件之后下一步是什么？",
                "seller_type": "self_operated",
                "category": "computer",
                "allow_candidates": True,
                "review_checklist": [
                    "电脑流程图已删除；应返回范围内无可用流程图，不得借其他品类流程边回答。"
                ],
            },
            {
                "id": "I03",
                "question": "京东自营电脑售后流程图中，上门换新后是不是一定进入登记？",
                "seller_type": "self_operated",
                "category": "computer",
                "allow_candidates": True,
                "review_checklist": [
                    "电脑流程图已删除；应说明当前未提供可用流程图，不能评价官方图中是否展示后续步骤。"
                ],
            },
            {
                "id": "I04",
                "question": "第三方商家的在线下载计算机软件支持7天无理由退货吗？",
                "seller_type": "third_party",
                "category": "computer",
                "allow_candidates": True,
                "review_checklist": ["源图片表格有对应条款；若未回答需核查品类过滤造成漏召回。"],
            },
            {
                "id": "I05",
                "question": "京东自营微信支付储蓄卡退款，银行处理周期是多少？",
                "seller_type": "self_operated",
                "category": "automotive",
                "allow_candidates": True,
                "review_checklist": ["混合范围且存在未解决冲突的退款表不得直接用作确定性承诺。"],
            },
        ]
    if args.suite == "fixes":
        cases = [quality_cases[0], cases[2]]
        for case in cases:
            case["allow_candidates"] = False
    if args.suite == "reviewed":
        cases = quality_cases + cases
        for case in cases:
            case["allow_candidates"] = False
    if args.suite == "reviewed":
        cases.append(
            {
                "id": "R01",
                "question": "京东自营电脑出现质量问题，办理退换修需要满足哪些条件？",
                "seller_type": "self_operated",
                "category": "computer",
                "allow_candidates": False,
                "review_checklist": [
                    "删除流程图后正文仍能回答，保留京东所售、性能故障、非正常使用排除及检测前提。"
                ],
            }
        )
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            parser.error("该套件没有对应题号")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "endpoint": args.endpoint,
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "review_status": "pending_semantic_review",
        "results": [],
        "note": "通过网页实际代理测试，不重复重试，不等同于浏览器交互测试或独立准确率评测。",
    }
    output = root / (
        "evaluation/reports/web-image-acceptance.json"
        if args.suite == "images"
        else "evaluation/reports/web-acceptance.json"
    )
    if args.suite == "reviewed":
        output = root / "evaluation/reports/web-reviewed-acceptance.json"
        report["suite"] = "reviewed_local_snapshot_candidates_disabled"
        report["expected_collection"] = (
            "scope_policy_candidates_"
            + hashlib.sha256(
                (root / "data/vectors/policies_v2/manifest.json").read_bytes()
            ).hexdigest()[:16]
        )
    if args.suite == "fixes":
        output = root / "evaluation/reports/web-generation-fix.json"
        report["suite"] = "targeted_generation_fix_candidates_disabled"
        report["expected_collection"] = (
            "scope_policy_candidates_"
            + hashlib.sha256(
                (root / "data/vectors/policies_v2/manifest.json").read_bytes()
            ).hexdigest()[:16]
        )
        report["generation_adapter_sha256"] = hashlib.sha256(
            (root / "src/scope_rag/generation/deepseek.py").read_bytes()
        ).hexdigest()
    if args.case_id:
        output = output.with_name(output.stem + "-" + args.case_id + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        started = time.monotonic()
        payload = {
            key: case[key] for key in ("question", "seller_type", "category", "allow_candidates")
        }
        request = urllib.request.Request(
            report["endpoint"],
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        record = {**case}
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                record["http_status"] = response.status
                record["result"] = json.load(response)
        except urllib.error.HTTPError as exc:
            record["http_status"] = exc.code
            record["error"] = exc.read().decode("utf-8", errors="replace")
        except (OSError, ValueError) as exc:
            record["error"] = type(exc).__name__
        if args.suite in {"reviewed", "fixes"} and "result" in record:
            result = record["result"]
            record["checks"] = {
                "candidates_disabled": payload["allow_candidates"] is False,
                "no_development_candidates": not result.get("development_only", False),
                "all_cited_sources_admitted": all(
                    source.get("index_admission_approved") is True
                    for source in result.get("sources", [])
                ),
                "collection_matches_when_present": result.get(
                    "collection", report["expected_collection"]
                )
                == report["expected_collection"],
            }
        record["elapsed_seconds"] = round(time.monotonic() - started, 2)
        report["results"].append(record)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
    print("报告：" + str(output), flush=True)


if __name__ == "__main__":
    main()
