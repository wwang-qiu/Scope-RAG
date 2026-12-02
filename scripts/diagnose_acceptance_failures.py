"""将首次失败题转为开发诊断，原始报告不覆盖，每题仅发起一次HTTP请求。"""

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


# 功能：只复测首次失败题，绑定原始报告哈希，保存实际错误分类及脱敏诊断。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--output-name", default="v1-failure-development-run.json")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".json"):
        parser.error("output-name必须是报告文件名")
    root = Path(__file__).resolve().parents[1]
    original_path = root / "evaluation/reports/v1-acceptance-first-run.json"
    original_raw = original_path.read_bytes()
    original = json.loads(original_raw)
    cases = [c for c in original["results"] if c.get("http_status") != 200]
    if args.case_ids:
        cases = [c for c in original["results"] if c["id"] in args.case_ids]
        if len(cases) != len(set(args.case_ids)):
            parser.error("存在未知题号")
    output = root / "evaluation/reports" / args.output_name
    if output.exists():
        raise ValueError("诊断报告已存在，不自动重复调用或覆盖")
    report = {
        "purpose": "development_diagnosis_not_independent_score",
        "original_report_sha256": hashlib.sha256(original_raw).hexdigest(),
        "original_cases": [c["id"] for c in cases],
        "results": [],
    }
    for case in cases:
        payload = {k: case[k] for k in ("question", "seller_type", "category", "allow_candidates")}
        started = time.monotonic()
        request = urllib.request.Request(
            "http://127.0.0.1:8002/api/v1/ask",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        record = {"id": case["id"], **payload}
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                record["http_status"] = response.status
                record["result"] = json.load(response)
        except urllib.error.HTTPError as exc:
            record["http_status"] = exc.code
            try:
                record["error"] = json.loads(exc.read())
            except ValueError:
                record["error"] = {"error_code": "non_json_error"}
        except (OSError, ValueError) as exc:
            record["error"] = {"error_code": type(exc).__name__}
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["results"].append(record)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
    assert (
        hashlib.sha256(original_path.read_bytes()).hexdigest() == report["original_report_sha256"]
    )
    print("原始首次报告未改变；诊断题数：" + str(len(cases)), flush=True)


if __name__ == "__main__":
    main()
