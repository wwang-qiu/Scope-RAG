"""用图片实际表格线恢复单元格并关联OCR，输出待审核表格。"""

import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]


# 功能：将连续的线像素位置聚成一条边框，降低粗线重复计数。
def line_positions(mask, axis, threshold):
    positions = np.flatnonzero(np.count_nonzero(mask, axis=axis) >= threshold)
    groups = []
    for value in positions:
        if not groups or value > groups[-1][-1] + 2:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [round(float(np.mean(group))) for group in groups]


# 功能：按共享边框是否缺失合并基础网格，拒绝非矩形合并区域。
def recover_cells(image):
    height, width = image.shape[:2]
    binary = np.where(np.max(image, axis=2) < 140, 255, 0).astype(np.uint8)
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((1, max(30, width // 20)), np.uint8)
    )
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((max(30, height // 50), 1), np.uint8)
    )
    xs = line_positions(vertical, 0, height * 0.04)
    ys = line_positions(horizontal, 1, width * 0.12)
    # 输入为整张表格截图；裁切边缘可能没有黑线，按图像边界补齐外围。
    xs = [0] + [x for x in xs if 4 < x < width - 5] + [width - 1]
    ys = [0] + [y for y in ys if 4 < y < height - 5] + [height - 1]
    if len(xs) < 3 or len(ys) < 3:
        raise ValueError("可用表格边框不足")
    rows, columns = len(ys) - 1, len(xs) - 1
    parent = list(range(rows * columns))

    # 功能：寻找基础网格所属的合并单元格。
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    # 功能：将中间没有边框的相邻网格归为同一个单元格。
    def union(a, b):
        parent[find(a)] = find(b)

    for r in range(rows):
        for c in range(columns):
            if c + 1 < columns:
                segment = vertical[ys[r] + 3 : ys[r + 1] - 2, xs[c + 1] - 2 : xs[c + 1] + 3]
                if not segment.size or np.mean(np.any(segment > 0, axis=1)) < 0.6:
                    union(r * columns + c, r * columns + c + 1)
            if r + 1 < rows:
                segment = horizontal[ys[r + 1] - 2 : ys[r + 1] + 3, xs[c] + 3 : xs[c + 1] - 2]
                if not segment.size or np.mean(np.any(segment > 0, axis=0)) < 0.6:
                    union(r * columns + c, (r + 1) * columns + c)
    groups = {}
    for r in range(rows):
        for c in range(columns):
            groups.setdefault(find(r * columns + c), []).append((r, c))
    cells = []
    for members in groups.values():
        r1, c1 = min(r for r, c in members), min(c for r, c in members)
        r2, c2 = max(r for r, c in members), max(c for r, c in members)
        if len(members) != (r2 - r1 + 1) * (c2 - c1 + 1):
            raise ValueError("边框恢复得到非矩形区域，需人工检查")
        cells.append(
            {
                "row": r1,
                "column": c1,
                "rowspan": r2 - r1 + 1,
                "colspan": c2 - c1 + 1,
                "bbox": [xs[c1], ys[r1], xs[c2 + 1], ys[r2 + 1]],
                "ocr_indices": [],
            }
        )
    return sorted(cells, key=lambda cell: (cell["row"], cell["column"])), rows, columns


# 功能：按文字框重叠面积归属单元格，保留无法可靠关联的文字及歧义。
def associate(cells, ocr):
    unmatched, ambiguous = [], []
    for index, polygon in enumerate(ocr["dt_polys"]):
        points = np.asarray(polygon)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        area = max(1, (x2 - x1) * (y2 - y1))
        scores = []
        for cell_index, cell in enumerate(cells):
            a, b, c, d = cell["bbox"]
            overlap = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
            scores.append((float(overlap / area), cell_index))
        scores.sort(reverse=True)
        if scores[0][0] < 0.5:
            unmatched.append(index)
            continue
        if len(scores) > 1 and scores[1][0] > 0.25:
            ambiguous.append(index)
        cells[scores[0][1]]["ocr_indices"].append(index)
    for cell in cells:
        indices = sorted(
            cell["ocr_indices"],
            key=lambda i: (
                min(p[1] for p in ocr["dt_polys"][i]),
                min(p[0] for p in ocr["dt_polys"][i]),
            ),
        )
        cell["ocr_indices"] = indices
        cell["text"] = "\n".join(ocr["rec_texts"][i] for i in indices)
    return unmatched, ambiguous


# 功能：按实际边框生成可阅读的HTML候选，记录模型坐标问题及检查边界。
def main():
    source_report = json.loads(
        (ROOT / "evaluation/reports/failed-images-table-structure-check.json").read_text(
            encoding="utf-8"
        )
    )
    output_rows = []
    for entry in source_report["images"]:
        base = (ROOT / entry["output_directory"]).parent
        output = base / "assembled"
        output.mkdir(exist_ok=True)
        try:
            ocr = json.loads(
                next((base / "text_recognition").glob("*_res.json")).read_text(encoding="utf-8")
            )
            source = Path(ocr["input_path"])
            assert hashlib.sha256(source.read_bytes()).hexdigest() == entry["sha256"]
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            model_data = json.loads(
                next((base / "table_structure").glob("*_res.json")).read_text(encoding="utf-8")
            )
            height, width = image.shape[:2]
            invalid_boxes = sum(
                any(x < 0 or x > width for x in box[::2])
                or any(y < 0 or y > height for y in box[1::2])
                for box in model_data["bbox"]
            )
            cells, rows, columns = recover_cells(image)
            unmatched, ambiguous = associate(cells, ocr)
            table = '<table border="1">'
            for r in range(rows):
                table += "<tr>"
                for cell in cells:
                    if cell["row"] == r:
                        table += (
                            f'<td rowspan="{cell["rowspan"]}" colspan="{cell["colspan"]}">'
                            + html.escape(cell["text"]).replace("\n", "<br>")
                            + "</td>"
                        )
                table += "</tr>"
            table += "</table>"
            assert len(BeautifulSoup(table, "html.parser").select("td")) == len(cells)
            preview = (
                '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                "<title>表格核对候选</title><style>"
                "body{font:16px/1.5 sans-serif;padding:20px}"
                "table{border-collapse:collapse}"
                "td{padding:8px;vertical-align:top;max-width:600px}</style><body>"
                "<p>机器候选，尚未审核。文字按坐标关联，不能据此认定政策正确。</p>"
                + table
                + "</body></html>"
            )
            (output / "table.html").write_text(preview, encoding="utf-8")
            details = {
                "source_id": entry["source_id"],
                "image_number": entry["image_number"],
                "sha256": entry["sha256"],
                "source": str(source),
                "method": "opencv_lines_and_ocr_overlap",
                "status": "machine_candidate_pending_review",
                "rows": rows,
                "columns": columns,
                "cells": cells,
                "unmatched_ocr_indices": unmatched,
                "ambiguous_ocr_indices": ambiguous,
                "slanext_out_of_bounds_boxes": invalid_boxes,
                "checks": {
                    "grid_rectangles_and_coverage": "passed",
                    "content_accuracy": "pending_review",
                },
                "used_for_retrieval": False,
            }
            (output / "table.json").write_text(
                json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            row = {
                k: details[k]
                for k in (
                    "source_id",
                    "image_number",
                    "status",
                    "rows",
                    "columns",
                    "slanext_out_of_bounds_boxes",
                )
            }
            row.update(cells=len(cells), unmatched=len(unmatched), ambiguous=len(ambiguous))
        except Exception as error:
            row = {"source_id": entry["source_id"], "status": "failed", "error": str(error)}
        row["output_directory"] = output.relative_to(ROOT).as_posix()
        output_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (ROOT / "evaluation/reports/failed-images-assembly-check.json").write_text(
        json.dumps(
            {"images": output_rows, "used_for_retrieval": False}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
