"""读取HTML表格单元格并恢复带来源归属的网格。"""

import re

from bs4 import BeautifulSoup, Tag


# 功能：保留行内文字和换行，避免span标签把词拆开。
def cell_text(cell: Tag) -> str:
    copy = BeautifulSoup(str(cell), "html.parser")
    for br in copy.find_all("br"):
        br.replace_with("\n")
    return "\n".join(
        line.strip() for line in copy.get_text().replace("\xa0", " ").splitlines() if line.strip()
    )


# 功能：展开行列合并并保留每个网格位置对应的原始单元格，不猜表头。
def parse_table(table: Tag, expected_headers: list[str]) -> dict:
    if table.find("table"):
        raise ValueError("暂不支持嵌套表格")
    rows = [row for row in table.find_all("tr") if row.find_parent("table") is table]
    width = len(expected_headers)
    if not rows or not width or len(rows) * width > 10000:
        raise ValueError("表格为空或超出首版规模")
    grid = [[None] * width for _ in rows]
    cells = []
    for r, row in enumerate(rows):
        column = 0
        for element in row.find_all(["th", "td"], recursive=False):
            while column < width and grid[r][column] is not None:
                column += 1
            spans = [str(element.get(name, "1")) for name in ("rowspan", "colspan")]
            if any(not re.fullmatch(r"[1-9]\d*", value) for value in spans):
                raise ValueError("不支持无效或不明确的合并范围")
            height, length = map(int, spans)
            if r + height > len(rows) or column + length > width:
                raise ValueError("合并单元格超出表格边界")
            identifier = f"cell_r{r}_c{column}"
            cell = {
                "cell_id": identifier,
                "row": r,
                "column": column,
                "rowspan": height,
                "colspan": length,
                "tag": element.name,
                "text": cell_text(element),
            }
            for target_r in range(r, r + height):
                for target_c in range(column, column + length):
                    if grid[target_r][target_c] is not None:
                        raise ValueError("合并单元格发生重叠")
                    grid[target_r][target_c] = identifier
            cells.append(cell)
            column += length
    if any(value is None for row in grid for value in row):
        raise ValueError("表格存在未解释的空位，不能默认为无条件")
    mapping = {cell["cell_id"]: cell for cell in cells}
    headers = [mapping[identifier]["text"] for identifier in grid[0]]

    # 功能：只忽略排版空白核对表头，不猜测列含义。
    def normalize(value: str) -> str:
        return re.sub(r"\s+", "", value)

    if list(map(normalize, headers)) != list(map(normalize, expected_headers)):
        raise ValueError("表头与已确认配置不一致")
    lines = []
    for r, row in enumerate(grid):
        values = [
            mapping[identifier]["text"].replace("|", "\\|").replace("\n", "<br>")
            for identifier in row
        ]
        lines.append("| " + " | ".join(values) + " |")
        if r == 0:
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
    return {
        "headers": headers,
        "row_count": len(rows),
        "column_count": width,
        "cells": cells,
        "grid": grid,
        "markdown": "\n".join(lines),
        "header_rule": "explicit_first_row_configuration",
    }
