"""按DOM顺序解析正文及显式配置的表格，遇到未支持内容明确停止。"""

import re

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from scope_rag.ingestion.html_table import parse_table

SELECTOR = "#pdfContainer .contxt"
BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "table"}


# 功能：清理排版空白，保留段内显式换行，不改写文字或标点。
def clean_text(text: str) -> str:
    return "\n".join(
        line.strip() for line in text.replace("\xa0", " ").splitlines() if line.strip()
    )


# 功能：生成正文内部可重新定位元素的CSS路径。
def dom_path(node: Tag, region: Tag) -> str:
    parts = []
    while node is not region:
        siblings = node.parent.find_all(node.name, recursive=False)
        index = next(i for i, item in enumerate(siblings, 1) if item is node)
        parts.append(f"{node.name}:nth-of-type({index})")
        node = node.parent
    return SELECTOR + (" > " + " > ".join(reversed(parts)) if parts else "")


# 功能：逐节点读取行内文字，避免span拆词，忽略脚本和注释。
def inline_text(node) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return str(node)
    if node.name in {"script", "style"}:
        return ""
    if node.name == "br":
        return "\n"
    return "".join(inline_text(child) for child in node.children)


# 功能：解析有序正文块，可显式保留图片占位，并验证文字覆盖与DOM定位。
def parse_text_html(
    html: str,
    expected_title: str,
    table_headers: list[str] | None = None,
    heading_levels: dict[str, int] | None = None,
    allow_images: bool = False,
) -> dict:
    # 仅规范标题匹配键，不改写正文和原文定位所用的文字。
    def heading_key(text: str) -> str:
        return re.sub(r"\s*[:：]\s*$", "：", clean_text(text))

    heading_levels = {heading_key(key): value for key, value in (heading_levels or {}).items()}
    if any(not 2 <= level <= 6 for level in heading_levels.values()):
        raise ValueError("显式小标题级别必须在2到6之间")
    soup = BeautifulSoup(html, "html.parser")
    regions = soup.select(SELECTOR)
    if len(regions) != 1:
        raise ValueError("正文区域缺失或不唯一")
    region = regions[0]
    titles = region.select(".help-tit1")
    if len(titles) != 1 or titles[0].get_text(strip=True) != expected_title:
        raise ValueError("正文标题不匹配")
    unsupported = ["iframe", "video", "canvas", "svg"]
    if not allow_images:
        unsupported.append("img")
    if region.find(unsupported):
        raise ValueError("纯文字解析器遇到非文字内容，应转交相应解析分支")
    if region.find("table") and (table_headers is None or len(region.find_all("table")) != 1):
        raise ValueError("表格没有显式配置或数量不符")
    for item in region.select("script, style"):
        item.decompose()
    blocks = []

    # 功能：保存一块文字及结构角色，标题依据显式配置、HTML标记和加粗编号判定。
    def emit(node: Tag, value: str, links: list[dict]) -> None:
        text = clean_text(value)
        if not text:
            return
        role, level = "paragraph", None
        if node is titles[0]:
            role, level = "heading", 1
        elif heading_key(text) in heading_levels:
            role, level = "heading", heading_levels[heading_key(text)]
        elif re.fullmatch(r"h[1-6]", node.name):
            role, level = "heading", int(node.name[1])
        elif node.name == "p" and node.find(["strong", "b"]):
            bold = "".join(item.get_text() for item in node.find_all(["strong", "b"]))
            # 完整加粗是前提；行内加粗标签不把整段提升为标题。
            numbered_heading = re.match(
                r"^(?:第[一二三四五六七八九十百零〇两0-9]+[条章节]|"
                r"[一二三四五六七八九十百零〇两]+[、．.]|\d+[、.])",
                text,
            )
            named_heading = heading_key(text) in {
                "适用范围：",
                "退换货时限：",
                "退换货原因：",
                "售后流程：",
                "注意事项：",
                "售后服务操作帮助",
                "商品返回补充说明",
                "取消订单后如何退款：",
                "退货后如何退款：",
            }
            if clean_text(bold) == text and (numbered_heading or named_heading):
                role, level = "heading", 2
        elif node.name == "li":
            role = "list_item"
        blocks.append(
            {
                "block_id": f"block_{len(blocks) + 1:03d}",
                "type": role,
                "heading_level": level,
                "text": text,
                "dom_path": dom_path(node, region),
                "links": links,
            }
        )

    # 功能：依照DOM顺序遍历块边界，避免嵌套容器造成重复文本。
    def walk(node: Tag) -> None:
        if node.name == "img":
            number = 1 + sum(block["type"] == "image" for block in blocks)
            blocks.append(
                {
                    "block_id": f"block_{len(blocks) + 1:03d}",
                    "type": "image",
                    "heading_level": None,
                    "text": f"[图片{number}：待识别整合，不可作为文字证据]",
                    "source_text": "",
                    "dom_path": dom_path(node, region),
                    "links": [],
                    "image": {
                        "number": number,
                        "src": node.get("src", ""),
                        "alt": node.get("alt", ""),
                        "status": "pending_recognition_integration",
                    },
                }
            )
            return
        if node.name == "table":
            parsed = parse_table(node, table_headers)
            blocks.append(
                {
                    "block_id": f"block_{len(blocks) + 1:03d}",
                    "type": "table",
                    "heading_level": None,
                    "text": parsed["markdown"],
                    "source_text": inline_text(node),
                    "table": parsed,
                    "dom_path": dom_path(node, region),
                    "links": [
                        {"text": a.get_text(), "href": a.get("href", "")}
                        for a in node.find_all("a")
                    ],
                }
            )
            return
        buffer = []
        buffer_links = []
        for child in node.children:
            if isinstance(child, Tag) and (
                child.name in BLOCK_TAGS
                or child.name == "img"
                or child.find(list(BLOCK_TAGS) + ["img"]) is not None
            ):
                emit(node, "".join(buffer), buffer_links)
                buffer = []
                buffer_links = []
                walk(child)
            else:
                buffer.append(inline_text(child))
                if isinstance(child, Tag):
                    anchors = [child] if child.name == "a" else child.find_all("a")
                    buffer_links.extend(
                        {"text": a.get_text(), "href": a.get("href", "")} for a in anchors
                    )
        emit(node, "".join(buffer), buffer_links)

    walk(region)

    # 功能：仅忽略排版空白比较覆盖，不容许漏掉任何正文字符。
    def normalize(text: str) -> str:
        return re.sub(r"\s+", "", text)

    if normalize("".join(block.get("source_text", block["text"]) for block in blocks)) != normalize(
        region.get_text()
    ):
        raise ValueError("提取文字与正文可见文字不一致")
    if sum(block["type"] == "image" for block in blocks) != len(region.find_all("img")):
        raise ValueError("图片引用数量不一致")
    preview = ""
    for block in blocks:
        prefix = "#" * block["heading_level"] + " " if block["type"] == "heading" else ""
        start = len(preview) + len(prefix)
        preview += prefix + block["text"] + "\n\n"
        block["preview_span"] = {"start": start, "end": start + len(block["text"])}
        if len(soup.select(block["dom_path"])) != 1:
            raise ValueError("块的DOM定位不唯一")
    return {
        "preview": preview,
        "blocks": blocks,
        "checks": {"visible_text_coverage": "passed_ignoring_whitespace", "dom_locators": "passed"},
    }
