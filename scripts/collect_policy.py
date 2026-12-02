"""下载来源清单中选定的一篇政策，保存原始网页和采集记录。"""

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx


# 功能：从来源清单选择材料，下载并验证网页，再保存原件和来源记录。
def collect(source_id: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    registry = root / "data/sources/sources.json"
    manifest = json.loads(registry.read_text(encoding="utf-8"))
    source = next(item for item in manifest["sources"] if item["source_id"] == source_id)
    if source["selection_status"] != "selected":
        raise ValueError("材料尚未选定，不能采集")
    if not re.fullmatch(r"[a-z0-9_]+", source_id):
        raise ValueError("来源编号格式不合法")

    with httpx.Client(timeout=30, follow_redirects=True) as client:
        response = client.get(source["url"])
        response.raise_for_status()
    if "text/html" not in response.headers.get("content-type", "").lower():
        raise ValueError("返回的不是HTML网页")

    # 功能校验使用解码文字，保存时仍保留下载的原始字节。
    encoding = None
    for candidate in dict.fromkeys([response.encoding, "utf-8", "gb18030"]):
        if candidate is None:
            continue
        try:
            html = response.content.decode(candidate)
        except (UnicodeError, LookupError):
            continue
        if source["title"] in html:
            encoding = candidate
            break
    if encoding is None:
        raise ValueError("未找到预期政策标题，可能是编码错误、登录页或页面改版")

    now = datetime.now(UTC)
    snapshot = now.strftime("%Y%m%dT%H%M%S%fZ")
    destination = root / "data/raw" / source_id / snapshot
    destination.mkdir(parents=True, exist_ok=False)
    raw_path = destination / "page.html"
    raw_path.write_bytes(response.content)
    record = {
        "schema_version": 1,
        "source": source,
        "requested_url": source["url"],
        "final_url": str(response.url),
        "fetched_at": now.isoformat(),
        "http_status": response.status_code,
        "content_type": response.headers.get("content-type"),
        "encoding": encoding,
        "raw_path": raw_path.relative_to(root).as_posix(),
        "byte_count": len(response.content),
        "sha256": hashlib.sha256(response.content).hexdigest(),
        "collection_status": "downloaded",
        "parse_status": "not_parsed",
        "review_status": "not_reviewed",
    }
    (destination / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # 所有原件和记录写完后才更新来源清单，避免把失败误报为采集成功。
    source["collection_status"] = "downloaded"
    source["latest_record"] = (destination / "record.json").relative_to(root).as_posix()
    registry.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


# 功能：读取命令行指定的来源编号并运行采集，失败时输出明确原因。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", default=None)
    group.add_argument("--all", action="store_true", help="顺序采集已选来源，跳过有效的已有快照")
    args = parser.parse_args()
    if args.all:
        report = collect_all()
        parser.exit(1 if report["failed"] else 0)
    try:
        print(collect(args.source or "jd_automotive_aftersale"))
    except (httpx.HTTPError, OSError, ValueError, StopIteration) as exc:
        parser.exit(1, f"采集失败：{exc}\n")


# 功能：顺序采集已选来源，单篇失败不阻断后续，保存每篇状态和可追溯报告。
def collect_all() -> dict:
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "data/sources/sources.json").read_text(encoding="utf-8"))
    results = []
    for source in registry["sources"]:
        if source["selection_status"] != "selected":
            continue
        try:
            previous = source.get("latest_record")
            if previous and (root / previous).is_file():
                record = json.loads((root / previous).read_text(encoding="utf-8"))
                raw = root / record["raw_path"]
                if (
                    raw.is_file()
                    and hashlib.sha256(raw.read_bytes()).hexdigest() == record["sha256"]
                ):
                    results.append(
                        {
                            "source_id": source["source_id"],
                            "status": "reused",
                            "record_path": previous,
                        }
                    )
                    print(f"复用：{source['title']}", flush=True)
                    continue
            destination = collect(source["source_id"])
            results.append(
                {
                    "source_id": source["source_id"],
                    "status": "downloaded",
                    "record_path": (destination / "record.json").relative_to(root).as_posix(),
                }
            )
            print(f"下载：{source['title']}", flush=True)
        except (httpx.HTTPError, OSError, ValueError, KeyError, StopIteration) as exc:
            results.append(
                {"source_id": source["source_id"], "status": "failed", "error": str(exc)}
            )
            print(f"失败：{source['title']}：{exc}", flush=True)
    report = {
        "downloaded": sum(item["status"] == "downloaded" for item in results),
        "reused": sum(item["status"] == "reused" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "results": results,
        "note": "只完成网页采集；新增资料未解析、未审核、未切分、未入库。",
    }
    folder = root / "evaluation/reports"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / ("collection_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"报告：{output}", flush=True)
    print(json.dumps({key: report[key] for key in ("downloaded", "reused", "failed")}), flush=True)
    return report


if __name__ == "__main__":
    main()
