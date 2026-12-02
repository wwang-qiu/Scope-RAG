"""只读检查采集材料，盘点正文、表格和图片，不执行解析入库。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup


# 功能：将项目内相对路径解析为安全的绝对路径，拒绝越界。
def project_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("文件路径超出项目目录")
    return path


# 功能：核对一篇材料的文件绑定和正文结构，盘点表格原始单元格及图片位置。
def inspect_source(root: Path, source: dict) -> dict:
    result = {"source_id": source["source_id"], "title": source["title"], "url": source["url"]}
    try:
        record_path = project_path(root, source["latest_record"])
        record = json.loads(record_path.read_text(encoding="utf-8"))
        path = project_path(root, record["raw_path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("网页哈希与采集记录不一致")
        if len(raw) != record["byte_count"] or record["http_status"] != 200:
            raise ValueError("采集状态或文件长度异常")
        if (
            record["source"]["source_id"] != source["source_id"]
            or record["requested_url"] != source["url"]
        ):
            raise ValueError("采集记录与来源清单绑定不一致")
        if urlparse(record["final_url"]).hostname != "help.jd.com":
            raise ValueError("采集最终地址不属于预期帮助中心")
        html = raw.decode(record["encoding"])
        soup = BeautifulSoup(html, "html.parser")
        regions = soup.select("#pdfContainer .contxt")
        if len(regions) != 1:
            raise ValueError("政策正文区域缺失或不唯一")
        region = regions[0]
        titles = region.select(".help-tit1")
        if len(titles) != 1 or titles[0].get_text(strip=True) != source["title"]:
            raise ValueError("标题与来源清单不一致")
        if len(region.get_text(strip=True)) <= len(source["title"]):
            raise ValueError("正文为空")
        tables = []
        for number, table in enumerate(region.find_all("table"), 1):
            rows = []
            for row in table.find_all("tr"):
                if row.find_parent("table") is not table:
                    continue
                cells = []
                for cell in row.find_all(["th", "td"], recursive=False):
                    cells.append(
                        {
                            "tag": cell.name,
                            "text": cell.get_text(" ", strip=True),
                            "rowspan": cell.get("rowspan", "1"),
                            "colspan": cell.get("colspan", "1"),
                        }
                    )
                rows.append(cells)
            tables.append(
                {
                    "table_number": number,
                    "row_count": len(rows),
                    "rows": rows,
                    "merged_cells": sum(
                        c["rowspan"] != "1" or c["colspan"] != "1" for row in rows for c in row
                    ),
                    "nested_tables": len(table.find_all("table")),
                }
            )
        images = []
        for number, image in enumerate(region.find_all("img"), 1):
            nearby = ""
            for previous in image.find_all_previous(["p", "h1", "h2", "h3", "div"]):
                if region not in previous.parents or previous is image.parent:
                    continue
                text = previous.get_text(strip=True)
                if text and len(text) <= 200:
                    nearby = text
                    break
            images.append(
                {
                    "image_number": number,
                    "url": urljoin(record["final_url"], image.get("src", "")),
                    "alt": image.get("alt", ""),
                    "nearby_text": nearby,
                    "recognition_status": "not_assessed_by_this_inspection",
                }
            )
        plain = re.sub(r"\s+", "", region.get_text())
        result.update(
            {
                "technical_status": "passed",
                "record_path": source["latest_record"],
                "raw_path": record["raw_path"],
                "raw_sha256": record["sha256"],
                "encoding": record["encoding"],
                "region_selector": "#pdfContainer .contxt",
                "text_chars": len(plain),
                "body_text_fingerprint": hashlib.sha256(plain.encode("utf-8")).hexdigest(),
                "tag_counts": dict(Counter(tag.name for tag in region.find_all(True))),
                "tables": tables,
                "images": images,
                "scope": {
                    "seller_type": source["seller_type"],
                    "product_category": source["product_category"],
                    "required_service_badges": source.get("required_service_badges", []),
                },
                "needs_section_scope_review": source["seller_type"]
                == "mixed_requires_section_review",
                "effective_date_confirmed": source.get("effective_date") is not None,
                "review_note": source.get("notes", ""),
            }
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update({"technical_status": "failed", "error": str(exc)})
    return result


# 功能：检查全部已选材料并汇总重复图片、结构及范围待核事项。
def inspect_collection(root: Path) -> dict:
    registry = json.loads((root / "data/sources/sources.json").read_text(encoding="utf-8"))
    results = [
        inspect_source(root, source)
        for source in registry["sources"]
        if source["selection_status"] == "selected"
    ]
    passed = [result for result in results if result["technical_status"] == "passed"]
    image_counts = Counter(image["url"] for result in passed for image in result["images"])
    text_counts = Counter(result["body_text_fingerprint"] for result in passed)
    summary = {
        "sources": len(results),
        "technical_passed": len(passed),
        "technical_failed": len(results) - len(passed),
        "sources_with_images": sum(bool(result["images"]) for result in passed),
        "image_occurrences": sum(image_counts.values()),
        "unique_image_urls": len(image_counts),
        "sources_with_tables": sum(bool(result["tables"]) for result in passed),
        "html_tables": sum(len(result["tables"]) for result in passed),
        "merged_cells": sum(
            table["merged_cells"] for result in passed for table in result["tables"]
        ),
        "text_only_sources": sum(
            not result["images"] and not result["tables"] for result in passed
        ),
        "mixed_scope_sources": sum(result["needs_section_scope_review"] for result in passed),
        "service_badge_sources": sum(
            bool(result["scope"]["required_service_badges"]) for result in passed
        ),
        "unknown_effective_date_sources": sum(
            not result["effective_date_confirmed"] for result in passed
        ),
    }
    return {
        "schema_version": 1,
        "checked_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "repeated_image_urls": {url: count for url, count in image_counts.items() if count > 1},
        "repeated_body_fingerprints": {
            digest: count for digest, count in text_counts.items() if count > 1
        },
        "sources": results,
        "limitations": [
            "只检查本地采集材料，未重新验证线上政策是否更新",
            "图片按引用URL盘点，本轮未执行OCR，也未据此确认图片文字和结构",
            "技术通过不代表业务范围、表格含义或政策有效期已审核",
            "没有切分、向量化或修改现有知识库",
        ],
    }


# 功能：执行材料检查，显式指定输出时创建新报告，不覆盖已有文件。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_collection(Path(__file__).resolve().parents[1])
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    raise SystemExit(1 if report["summary"]["technical_failed"] else 0)


if __name__ == "__main__":
    main()
