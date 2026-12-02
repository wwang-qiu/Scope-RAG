"""从已采集HTML提取政策正文，保留图片缺口和来源信息，不进行切分。"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urljoin

from scope_rag.ingestion.html_text import parse_text_html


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


# 功能：解析指定政策的正文、表格与图片引用，保存统一结构及可追溯位置。
def parse(source_id: str, allow_images: bool = False) -> Path:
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
    destination = root / "data/processed" / source_id / record_path.parent.name / "parsed"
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
    parser.add_argument("--source", required=True)
    parser.add_argument("--allow-images", action="store_true", help="正文保留图片占位及来源")
    args = parser.parse_args()
    try:
        print(parse(args.source, args.allow_images))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(1, f"解析失败：{exc}\n")


if __name__ == "__main__":
    main()
