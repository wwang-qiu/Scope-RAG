"""按章节、逻辑表格行和流程关系组织候选块，再按长度和真实token预算分窗。"""

import hashlib
import json
import re
from collections.abc import Callable

from bs4 import BeautifulSoup

CONFIG = {
    "version": "structured_window_v2",
    "max_chars": 500,
    "overlap_chars": 60,
    "max_tokens": 480,
    "shared_cell_inline_chars": 160,
}


# 功能：用来源、结构位置及内容生成确定性标识，不依赖机器绝对路径。
def identifier(prefix: str, value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return prefix + "_" + hashlib.sha256(encoded).hexdigest()[:24]


# 功能：优先在句末断开，长度超过预算时缩短窗口；保留连续覆盖和字符重叠。
def windows(text: str, prefix: str, count: Callable[[str], int], config: dict) -> list[dict]:
    size, overlap, budget = config["max_chars"], config["overlap_chars"], config["max_tokens"]
    if not 0 <= overlap < size or not 1 <= budget <= 480:
        raise ValueError("切分参数不合法")
    if count(prefix) >= budget:
        raise ValueError("标题和范围前缀已耗尽token预算")
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        while count(prefix + text[start:end]) > budget:
            end = start + (end - start) // 2
            if end <= start:
                raise ValueError("单字符加前缀仍超过token预算")
        if end < len(text):
            boundaries = [m.end() for m in re.finditer(r"[。；;\n]", text[start:end])]
            if boundaries and boundaries[-1] >= (end - start) // 2:
                end = start + boundaries[-1]
        if not text[start:end].strip():
            raise ValueError("切出空白块")
        pieces.append({"text": text[start:end], "start": start, "end": end})
        if end == len(text):
            break
        # 窗口很短时限制重叠为半窗，保证稳定推进。
        start = end - min(overlap, (end - start) // 2)
    return pieces


# 功能：读取表格HTML为原始单元格及展开网格，拒绝缺格、重叠和越界。
def table_grid(markup: str) -> tuple[list[list[str]], dict[str, dict]]:
    table = BeautifulSoup(markup, "html.parser").find("table")
    if table is None:
        raise ValueError("表格HTML缺失")
    rows, occupied, cells = table.find_all("tr"), {}, {}
    for r, tr in enumerate(rows):
        c = 0
        for td in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in occupied:
                c += 1
            rs, cs = int(td.get("rowspan", 1)), int(td.get("colspan", 1))
            if min(rs, cs) < 1 or r + rs > len(rows):
                raise ValueError("合并范围不合法")
            key = f"cell_r{r}_c{c}"
            copy = BeautifulSoup(str(td), "html.parser")
            for br in copy.find_all("br"):
                br.replace_with("\n")
            cells[key] = {
                "cell_id": key,
                "row": r,
                "column": c,
                "rowspan": rs,
                "colspan": cs,
                "text": copy.get_text().strip(),
            }
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    if (rr, cc) in occupied:
                        raise ValueError("合并格重叠")
                    occupied[rr, cc] = key
            c += cs
    width = max(c for r, c in occupied) + 1
    if set(occupied) != {(r, c) for r in range(len(rows)) for c in range(width)}:
        raise ValueError("表格缺格")
    return [[occupied[r, c] for c in range(width)] for r in range(len(rows))], cells


# 功能：为一份结构化文档生成候选块及父上下文，保留范围、审核和冲突标记。
# 功能：按用户要求永久排除电脑自营图片1，避免重新解析后误入知识库。
def excluded_image(source_id, number):
    return source_id == "jd_computer_self" and number == 1


def build_document(
    meta: dict,
    structure: dict,
    image_payloads: dict,
    scope_profile: dict,
    conflict_ids: list[str],
    count: Callable[[str], int],
    config: dict | None = None,
) -> dict:
    config = config or CONFIG
    parents, units, excluded = {}, [], []
    source = meta["source_id"]

    # 功能：保存完整父上下文；父内容不直接作为向量化输入。
    def parent(text, locator, kind):
        pid = identifier("parent", [config, source, meta["body_sha256"], locator, kind, text])
        parents[pid] = {
            "parent_id": pid,
            "source_id": source,
            "kind": kind,
            "text": text,
            "locator": locator,
        }
        return pid

    doc_id = parent("文档：" + meta["title"], {"body_path": meta["body_path"]}, "document")
    stack = []

    # 功能：保存不可跨越结构边界的切分单元及其追溯位置。
    def unit(text, locator, kind, required=None):
        if text.strip():
            units.append(
                {
                    "text": text,
                    "locator": locator,
                    "kind": kind,
                    "section": [s[1] for s in stack],
                    "parent_id": stack[-1][2] if stack else doc_id,
                    "required_parent_ids": list(dict.fromkeys(required or [])),
                }
            )

    # 功能：把表头与完整逻辑行配对，展开共享条件，长共享格保存为必需父上下文。
    def rows_to_units(grid, cells, locator, header_rows, explicit_headers=None):
        width = len(grid[0])
        if explicit_headers:
            headers = explicit_headers
        else:
            headers = []
            for c in range(width):
                seen = list(dict.fromkeys(grid[r][c] for r in range(header_rows)))
                headers.append(" / ".join(cells[k]["text"] for k in seen))
        if len(headers) != width:
            raise ValueError("表头列数不符")
        footnotes = [v for v in cells.values() if v["row"] >= header_rows and v["colspan"] == width]
        foot_ids = [
            parent(v["text"], {**locator, "cell_ids": [v["cell_id"]]}, "table_note")
            for v in footnotes
        ]
        for r in range(header_rows, len(grid)):
            keys = list(dict.fromkeys(grid[r]))
            if len(keys) == 1 and cells[keys[0]]["colspan"] == width:
                continue
            values, required = [], list(foot_ids)
            for key in keys:
                cell = cells[key]
                labels = list(
                    dict.fromkeys(headers[c] for c, value in enumerate(grid[r]) if value == key)
                )
                value = cell["text"]
                if cell["rowspan"] > 1 and len(value) > config["shared_cell_inline_chars"]:
                    pid = parent(value, {**locator, "cell_ids": [key]}, "shared_table_cell")
                    required.append(pid)
                    value = "〔共享条件见必需父上下文〕"
                values.append(" / ".join(labels) + "：" + value)
            unit(
                "\n".join(values),
                {**locator, "table_row": r, "cell_ids": keys},
                "table_row",
                required,
            )

    for block in structure["blocks"]:
        locator = {
            "block_id": block["block_id"],
            "dom_path": block["dom_path"],
            "preview_span": block["preview_span"],
            "preview_span_basis": "unicode_characters_with_LF_newlines",
            "links": block.get("links", []),
        }
        if block["type"] == "heading":
            level = block["heading_level"]
            while stack and stack[-1][0] >= level:
                stack.pop()
            pid = parent(block["text"], locator, "section")
            stack.append((level, block["text"], pid))
        elif block["type"] == "table":
            data = block["table"]
            rows_to_units(
                data["grid"], {c["cell_id"]: c for c in data["cells"]}, locator, 1, data["headers"]
            )
        elif block["type"] == "image":
            image = block["image"]
            if excluded_image(source, image["number"]):
                excluded.append({"locator": locator, "reason": "user_requested_image_removal"})
                continue
            data = image_payloads[block["block_id"]]
            locator.update(
                image_number=image["number"],
                image_sha256=image["sha256"],
                artifact_path=image["recognized_content_path"],
            )
            if source == "jd_refund_after_cancel_return":
                excluded.append(
                    {
                        "locator": locator,
                        "reason": "旧退款表特殊布局含义及版本待确认，整图隔离，不生成可检索候选",
                    }
                )
                continue
            if "cells" in data or "table_res_list" in data:
                if "cells" in data:
                    markup = data.get("table_html")
                    if not markup:
                        markup = "<table>"
                        for r in range(data["rows"]):
                            markup += "<tr>"
                            for c in data["cells"]:
                                if c["row"] == r:
                                    import html

                                    markup += (
                                        f'<td rowspan="{c["rowspan"]}" colspan="{c["colspan"]}">'
                                        + html.escape(c["text"])
                                        + "</td>"
                                    )
                            markup += "</tr>"
                        markup += "</table>"
                else:
                    markup = data["table_res_list"][0]["pred_html"]
                grid, cells = table_grid(markup)
                header_rows = (
                    3
                    if source == "jd_refund_timing" and image["number"] == 1
                    else (2 if source == "jd_refund_timing" else 1)
                )
                headers = (
                    [
                        "支付类别",
                        "支付渠道",
                        "资金来源",
                        "退款方式",
                        "京东退款处理周期",
                        "银行退款处理周期",
                    ]
                    if header_rows == 3
                    else None
                )
                rows_to_units(grid, cells, locator, header_rows, headers)
            elif data.get("kind") == "flowchart":
                nodes = {n["id"]: n["text"] for n in data["nodes"]}
                for index, edge in enumerate(data["edges"]):
                    text = nodes[edge["from"]] + " → " + nodes[edge["to"]]
                    if edge.get("label"):
                        text += "（" + edge["label"] + "）"
                    unit(
                        text,
                        {**locator, "edge_index": index, "node_ids": [edge["from"], edge["to"]]},
                        "flow_edge",
                    )
            else:
                for key in ["steps", "observations"]:
                    for index, text in enumerate(data.get(key, [])):
                        unit(
                            text, {**locator, "json_field": key, "item_index": index}, "image_note"
                        )
        else:
            if re.fullmatch(r"\d{4}(?:-\d{1,2}-\d{1,2}|年\d{1,2}月\d{1,2}日)", block["text"]):
                excluded.append(
                    {
                        "locator": locator,
                        "reason": "独立页面日期保留在来源记录，不作为政策规则或生效日期",
                    }
                )
            else:
                unit(block["text"], locator, "paragraph")

    chunks = []
    for item in units:
        section = " / ".join(item["section"])
        scope = {"platform": "jd", **meta["scope"]}
        prefix = (
            f"标题：{meta['title']}\n小节：{section}\n"
            f"商家：{scope['seller_type']}；品类：{scope.get('product_category')}\n"
        )
        pieces = windows(item["text"], prefix, count, config)
        full_id = parent(item["text"], item["locator"], "complete_unit")
        for piece in pieces:
            required = item["required_parent_ids"] + ([full_id] if len(pieces) > 1 else [])
            retrieval_text = prefix + piece["text"]
            cid = identifier(
                "chunk",
                [
                    config,
                    source,
                    meta["body_sha256"],
                    item["locator"],
                    piece["start"],
                    piece["end"],
                    retrieval_text,
                ],
            )
            chunks.append(
                {
                    "chunk_id": cid,
                    "chunk_index": len(chunks),
                    "source_id": source,
                    "source_url": meta["url"],
                    "title": meta["title"],
                    "section": section,
                    "kind": item["kind"],
                    "text": piece["text"],
                    "retrieval_text": retrieval_text,
                    "token_count": count(retrieval_text),
                    "body_path": meta["body_path"],
                    "body_sha256": meta["body_sha256"],
                    "locator": item["locator"],
                    "unit_span": {"start": piece["start"], "end": piece["end"]},
                    "complete_unit_id": full_id,
                    "parent_id": item["parent_id"],
                    "required_parent_ids": list(dict.fromkeys(required)),
                    "scope": scope,
                    "scope_conditions": scope_profile.get("scope_conditions", []),
                    "conflict_ids": conflict_ids,
                    "review_status": meta["review_status"],
                    "source_information_gaps": meta.get("source_information_gaps", []),
                    "source_interpretation_notes": meta.get("source_interpretation_notes", []),
                    "index_admission_approved": False,
                    "status": "development_candidate",
                }
            )
    return {
        "chunks": chunks,
        "parents": list(parents.values()),
        "excluded": excluded,
        "unit_count": len(units),
    }
