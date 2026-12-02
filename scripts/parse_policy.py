"""从已采集HTML提取政策正文，保留图片缺口和来源信息，不进行切分。"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from scope_rag.ingestion.html_text import parse_text_html


# 功能：定位京东帮助页正文，保留段落和图片位置，拒绝静默压平表格。
def extract(html: str, expected_title: str, base_url: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    regions = soup.select("#pdfContainer .contxt")
    if len(regions) != 1:
        raise ValueError("政策正文区域缺失或不唯一，请检查页面结构")
    region = regions[0]
    title = region.select_one(".help-tit1")
    if title is None or title.get_text(strip=True) != expected_title:
        raise ValueError("正文标题与来源清单不一致")
    if region.find("table") is not None:
        raise ValueError("当前简版解析器不支持表格，需人工检查")
    for node in region.select("script, style"):
        node.decompose()
    title.decompose()
    images = []
    for image in region.find_all("img"):
        number = len(images) + 1
        images.append(
            {
                "id": number,
                "url": urljoin(base_url, image.get("src", "")),
                "alt": image.get("alt", ""),
                "status": "not_recognized",
            }
        )
        image.replace_with(f"[图片{number}：未识别，内容不可作为文字证据]")
    # 保留段落边界；br是原文换行，span等行内标签不额外插入空格。
    for br in region.find_all("br"):
        br.replace_with("\n")
    for block in region.find_all(["p", "div", "li", "h1", "h2", "h3", "h4"]):
        block.insert_before("\n\n")
        block.insert_after("\n\n")
    paragraphs = [line.strip() for line in region.get_text().splitlines() if line.strip()]
    if not paragraphs:
        raise ValueError("正文为空")
    body = "# " + expected_title + "\n\n" + "\n\n".join(paragraphs) + "\n"
    return {"body": body, "images": images, "paragraph_count": len(paragraphs)}


# 功能：验证原始网页哈希，调用解析器，并将正文与解析记录保存到独立目录。
def parse(source_id: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "data/sources/sources.json").read_text(encoding="utf-8"))
    source = next(item for item in registry["sources"] if item["source_id"] == source_id)
    record_path = root / source["latest_record"]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    raw = (root / record["raw_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("原始网页已变化，停止解析")
    result = extract(raw.decode(record["encoding"]), source["title"], record["final_url"])
    destination = root / "data/processed" / source_id / record_path.parent.name
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "body.txt").write_text(result["body"], encoding="utf-8", newline="\n")
    metadata = {
        "source_id": source_id,
        "title": source["title"],
        "url": record["final_url"],
        "seller_type": source["seller_type"],
        "product_category": source["product_category"],
        "source_record": record_path.relative_to(root).as_posix(),
        "raw_sha256": record["sha256"],
        "parser_version": "jd_text_v1",
        "selector": "#pdfContainer .contxt",
        "body_path": (destination / "body.txt").relative_to(root).as_posix(),
        "body_sha256": hashlib.sha256(result["body"].encode("utf-8")).hexdigest(),
        "paragraph_count": result["paragraph_count"],
        "images": result["images"],
        "parse_status": "text_extracted_with_image_gaps" if result["images"] else "text_extracted",
        "review_status": "pending_review",
    }
    (destination / "parse.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


# 功能：按已核对的来源配置章节层级，不将带编号的具体规则或行内标签当标题。
def get_heading_levels(source_id: str) -> dict[str, int]:
    category_headings = {
        "退换货时限：": 2,
        "退换货原因：": 2,
        "售后流程：": 2,
        "注意事项：": 2,
    }
    if source_id in {"jd_mobile_digital_self", "jd_computer_self", "jd_home_self"}:
        return category_headings
    profiles = {
        "jd_office_software_third_party": {
            "一、商品退/换货服务：": 2,
            "二、运费：": 2,
            "1、退换货时限": 3,
            "2、退换货原因": 3,
            "3、注意事项": 3,
        },
        "jd_third_party_seven_days": {
            "第一条 商品完好说明": 2,
            "第二条 运费说明": 2,
            "第三条 7天无理由退货分类": 2,
            "第四条 商品七无无理由退货说明": 2,
            "第五条 商品详情页7天无理由退货政策文案介绍": 2,
        },
        "jd_third_party_process": {
            "售后服务操作帮助": 2,
            "商品返回补充说明": 2,
            "第三方卖家商品售后服务运费规则：": 2,
        },
        "jd_aftersale_application": {"注：": 2},
        "jd_third_party_30day_warranty": {
            "一、服务介绍": 2,
            "服务标识查看方式如下：": 3,
            "电脑端：": 4,
            "手机端：": 4,
            "二、服务流程": 2,
            "三、服务说明": 2,
        },
        "jd_refund_after_cancel_return": {
            "取消订单后如何退款：": 2,
            "京东自营商品订单：": 3,
            "第三方卖家商品订单：": 3,
            "退货后如何退款：": 2,
        },
    }
    return profiles.get(source_id, {})


# 功能：在独立parse_v2目录保存纯文字解析结果和可追溯结构，不覆盖旧结果。
def parse_v2(source_id: str, allow_images: bool = False) -> Path:
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "data/sources/sources.json").read_text(encoding="utf-8"))
    source = next(item for item in registry["sources"] if item["source_id"] == source_id)
    record_path = (root / source["latest_record"]).resolve()
    if not record_path.is_relative_to(root):
        raise ValueError("采集记录路径超出项目")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    raw_path = (root / record["raw_path"]).resolve()
    if not raw_path.is_relative_to(root):
        raise ValueError("网页路径超出项目")
    raw = raw_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("网页哈希不符")
    if record["source"]["source_id"] != source_id:
        raise ValueError("采集记录来源不符")
    table_headers = None
    if source_id == "jd_third_party_general":
        table_headers = [
            "退换类别",
            "具体描述",
            "是否支持7天（含）内退换货",
            "是否支持15天（含）内换货",
            "是否收取返回运费",
            "备注",
        ]
    elif source_id == "jd_self_return_shipping":
        table_headers = ["问题", "非PLUS会员", "PLUS会员"]
    elif source_id == "jd_third_party_return_shipping":
        table_headers = ["订单签收后", "商品问题类型", "商品包邮情况", "处理规则", "备注"]
    heading_levels = get_heading_levels(source_id)
    result = parse_text_html(
        raw.decode(record["encoding"]), source["title"], table_headers, heading_levels, allow_images
    )
    # 功能：将图片占位绑定到已下载原图并核对哈希，不冒充完成图片识别。
    image_blocks = [block for block in result["blocks"] if block["type"] == "image"]
    if image_blocks:
        inventory = json.loads(
            (root / "evaluation/reports/image-inventory-v1.json").read_text(encoding="utf-8")
        )
        entries = [item for item in inventory["images"] if item["source_id"] == source_id]
        if len(entries) != len(image_blocks):
            raise ValueError("图片清单与正文图片数量不一致")
        for block, entry in zip(image_blocks, entries, strict=True):
            image = block["image"]
            if (
                image["number"] != entry["image_number"]
                or urljoin(source["url"], image["src"]) != entry["image_url"]
            ):
                raise ValueError("图片顺序或来源不一致")
            image_path = (root / entry["local_path"]).resolve()
            if not image_path.is_relative_to(root):
                raise ValueError("图片路径超出项目")
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("图片哈希不符")
            image.update(
                {
                    "url": entry["image_url"],
                    "local_path": entry["local_path"],
                    "sha256": entry["sha256"],
                    "classification": entry["classification"],
                }
            )
        result["checks"]["image_references_and_hashes"] = "passed"
    destination = root / "data/processed" / source_id / record_path.parent.name / "parse_v2"
    destination.mkdir(parents=True, exist_ok=False)
    preview_path = destination / "body.md"
    preview_path.write_text(result["preview"], encoding="utf-8", newline="\n")
    structure = {
        "source_id": source_id,
        "raw_path": record["raw_path"],
        "raw_sha256": record["sha256"],
        "preview_path": preview_path.relative_to(root).as_posix(),
        "blocks": result["blocks"],
        "tables": [
            {"block_id": block["block_id"], **block["table"]}
            for block in result["blocks"]
            if block["type"] == "table"
        ],
        "images": [
            {"block_id": block["block_id"], "dom_path": block["dom_path"], **block["image"]}
            for block in image_blocks
        ],
    }
    structure_path = destination / "structure.json"
    structure_path.write_text(
        json.dumps(structure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    metadata = {
        "parser_version": (
            "jd_mixed_v2"
            if image_blocks
            else "jd_table_v2"
            if structure["tables"]
            else "jd_text_v2"
        ),
        "source_id": source_id,
        "title": source["title"],
        "url": source["url"],
        "source_record": source["latest_record"],
        "scope": {
            "seller_type": source["seller_type"],
            "product_category": source["product_category"],
            "required_service_badges": source.get("required_service_badges", []),
        },
        "effective_date": source.get("effective_date"),
        "visible_date_markers": [
            block["text"]
            for block in result["blocks"]
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", block["text"])
        ],
        "raw_sha256": record["sha256"],
        "body_sha256": hashlib.sha256(preview_path.read_bytes()).hexdigest(),
        "structure_sha256": hashlib.sha256(structure_path.read_bytes()).hexdigest(),
        "block_count": len(result["blocks"]),
        "heading_count": sum(block["type"] == "heading" for block in result["blocks"]),
        "table_count": len(structure["tables"]),
        "checks": result["checks"],
        "parse_status": (
            "text_extracted_with_image_gaps"
            if image_blocks
            else "text_and_table_extracted"
            if structure["tables"]
            else "text_extracted"
        ),
        "image_count": len(image_blocks),
        "unresolved_images": [block["block_id"] for block in image_blocks],
        "review_status": "pending_business_review",
        "note": "自动文字覆盖和定位检查通过不代表业务适用性或有效期已确认；未切分、未入库",
    }
    (destination / "parse.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {key: metadata[key] for key in ("block_count", "heading_count", "parse_status")},
            ensure_ascii=False,
        )
    )
    return destination


# 功能：解析指定来源的最新采集快照，失败时输出原因。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="jd_automotive_aftersale")
    parser.add_argument("--v2", action="store_true", help="纯文字结构化解析，写入独立parse_v2目录")
    parser.add_argument("--allow-images", action="store_true", help="V2正文保留图片占位及来源")
    args = parser.parse_args()
    if args.allow_images and not args.v2:
        parser.error("--allow-images需与--v2一起使用")
    try:
        print(parse_v2(args.source, args.allow_images) if args.v2 else parse(args.source))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(1, f"解析失败：{exc}\n")


if __name__ == "__main__":
    main()
