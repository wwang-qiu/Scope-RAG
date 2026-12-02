"""验证结构切分的预算、覆盖、表格共享条件、追溯与隔离行为。"""

import unittest

from scope_rag.ingestion.policy_chunks import CONFIG, build_document, table_grid, windows


class PolicyChunkTests(unittest.TestCase):
    # 功能：构造最小文档和原文定位，避免依赖模型下载。
    def setUp(self):
        self.meta = {
            "source_id": "test",
            "body_sha256": "snapshot",
            "body_path": "body.md",
            "title": "测试政策",
            "url": "https://example.com",
            "scope": {"seller_type": "third_party", "product_category": None},
            "review_status": "pending_review",
        }

    # 功能：构造携带定位的段落或标题。
    def block(self, text, kind="paragraph", number=1):
        return {
            "block_id": f"b{number}",
            "dom_path": f"p:nth-of-type({number})",
            "preview_span": {"start": 0, "end": len(text)},
            "type": kind,
            "heading_level": 2 if kind == "heading" else None,
            "text": text,
        }

    # 功能：长规则分窗仍完整覆盖，使用实际前缀预算且保留重叠。
    def test_windows_cover_and_budget(self):
        text = "安装后不支持无理由退货；质量问题另行处理。" * 60
        parts = windows(text, "标题：政策\n", len, CONFIG)
        end = 0
        for part in parts:
            self.assertLessEqual(part["start"], end)
            self.assertEqual(text[part["start"] : part["end"]], part["text"])
            self.assertLessEqual(len("标题：政策\n" + part["text"]), 480)
            end = max(end, part["end"])
        self.assertEqual(end, len(text))
        self.assertGreater(parts[0]["end"], parts[1]["start"])

    # 功能：多个章节不混切，重跑ID相同，正文变更后ID变化。
    def test_sections_and_identity(self):
        blocks = [
            self.block("退货", "heading"),
            self.block("不支持。", number=2),
            self.block("运费", "heading", 3),
            self.block("商家承担。", number=4),
        ]
        args = (self.meta, {"blocks": blocks}, {}, {}, [], len)
        first, again = build_document(*args), build_document(*args)
        self.assertEqual(first, again)
        self.assertEqual([c["section"] for c in first["chunks"]], ["退货", "运费"])
        self.assertTrue(all(not c["index_admission_approved"] for c in first["chunks"]))
        changed = {**self.meta, "body_sha256": "new_snapshot"}
        second = build_document(changed, {"blocks": blocks}, {}, {}, [], len)
        self.assertNotEqual(first["chunks"][0]["chunk_id"], second["chunks"][0]["chunk_id"])

    # 功能：复杂网格保留共享归属，拒绝越界跨度和缺格。
    def test_grid_merge_validation(self):
        markup = (
            '<table><tr><td>A</td><td>B</td></tr><tr><td rowspan="2">共同条件</td>'
            "<td>甲</td></tr><tr><td>乙</td></tr></table>"
        )
        grid, _ = table_grid(markup)
        self.assertEqual(grid[1][0], grid[2][0])
        for bad in [
            markup.replace('rowspan="2"', 'rowspan="5"'),
            "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td></tr></table>",
        ]:
            with self.assertRaises(ValueError):
                table_grid(bad)

    # 功能：长共享格变为必需父上下文，各逻辑行不丢条件归属。
    def test_shared_cell_parent(self):
        common = "商品及附件完整。" * 40
        markup = (
            '<table><tr><td>品类</td><td>条件</td><td>规则</td></tr><tr><td>甲</td><td rowspan="2">'
            + common
            + "</td><td>规则甲</td></tr><tr><td>乙</td><td>规则乙</td></tr></table>"
        )
        block = self.block("image", "image")
        block["image"] = {
            "number": 1,
            "sha256": "image",
            "recognized_content_path": "reviewed.json",
        }
        payload = {"cells": [], "table_html": markup}
        result = build_document(self.meta, {"blocks": [block]}, {"b1": payload}, {}, [], len)
        self.assertEqual(len(result["chunks"]), 2)
        first, second = result["chunks"]
        self.assertEqual(first["required_parent_ids"], second["required_parent_ids"])
        parent = next(
            p for p in result["parents"] if p["parent_id"] == first["required_parent_ids"][0]
        )
        self.assertEqual(parent["text"], common)
        self.assertIn("规则甲", first["text"])
        self.assertIn("规则乙", second["text"])

    # 功能：过长原规则必须能回到完整父单元，避免片段被误当完整结论。
    def test_fragment_parent_and_conflicts(self):
        text = "原规则有条件，不能省略。" * 100
        result = build_document(self.meta, {"blocks": [self.block(text)]}, {}, {}, ["C02"], len)
        self.assertGreater(len(result["chunks"]), 1)
        for c in result["chunks"]:
            self.assertIn(c["complete_unit_id"], c["required_parent_ids"])
            self.assertEqual(c["conflict_ids"], ["C02"])

    # 功能：旧版含义未确认的退款图片必须隔离，不从特殊布局生成错误行。
    def test_ambiguous_refund_exclusion(self):
        meta = {**self.meta, "source_id": "jd_refund_after_cancel_return"}
        block = self.block("image", "image")
        block["image"] = {
            "number": 1,
            "sha256": "image",
            "recognized_content_path": "reviewed.json",
        }
        result = build_document(meta, {"blocks": [block]}, {"b1": {}}, {}, ["C01"], len)
        self.assertEqual(result["chunks"], [])
        self.assertEqual(len(result["excluded"]), 1)

    # 功能：页面日期不能被当成独立政策，也不能无依据变成生效时间。
    def test_standalone_date_excluded(self):
        result = build_document(self.meta, {"blocks": [self.block("2017-08-08")]}, {}, {}, [], len)
        self.assertEqual(result["chunks"], [])
        self.assertEqual(len(result["excluded"]), 1)


if __name__ == "__main__":
    unittest.main()
