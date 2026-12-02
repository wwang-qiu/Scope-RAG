"""检查HTML表格的行列归属、正文顺序和失败分支。"""

import unittest

from bs4 import BeautifulSoup

from scope_rag.ingestion.html_table import parse_table
from scope_rag.ingestion.html_text import parse_text_html


class HtmlTableTests(unittest.TestCase):
    # 功能：检查跨行和跨列共享单元格的原始归属没有丢失。
    def test_spans_keep_ownership(self):
        html = (
            "<table><tr><td>条件</td><td>结果</td></tr>"
            '<tr><td rowspan="2">7天内</td><td>买家承担</td></tr>'
            '<tr><td>卖家承担</td></tr><tr><td colspan="2">共享说明</td></tr></table>'
        )
        result = parse_table(BeautifulSoup(html, "html.parser").table, ["条件", "结果"])
        self.assertEqual((result["row_count"], result["column_count"]), (4, 2))
        self.assertEqual(result["grid"][1][0], result["grid"][2][0])
        self.assertEqual(result["grid"][3][0], result["grid"][3][1])
        self.assertEqual(len(result["cells"]), 6)

    # 功能：检查表格位于原文顺序中，表前条件和表后说明都保留。
    def test_document_order(self):
        html = (
            '<div id="pdfContainer"><div class="contxt">'
            '<div class="help-tit1">测试</div><p>表前条件</p>'
            "<table><tr><th>条件</th><th>结果</th></tr>"
            "<tr><td>质量问题</td><td>卖家承担</td></tr></table>"
            "<p>表后例外</p></div></div>"
        )
        result = parse_text_html(html, "测试", ["条件", "结果"])
        self.assertEqual(
            [block["type"] for block in result["blocks"]],
            ["heading", "paragraph", "table", "paragraph"],
        )
        preview = result["preview"]
        self.assertLess(preview.index("表前条件"), preview.index("质量问题"))
        self.assertLess(preview.index("质量问题"), preview.index("表后例外"))
        for block in result["blocks"]:
            span = block["preview_span"]
            self.assertEqual(preview[span["start"] : span["end"]], block["text"])

    # 功能：检查表头不符、行列缺口及非法合并范围会阻断解析。
    def test_invalid_tables(self):
        cases = [
            "<table><tr><td>错误表头</td><td>结果</td></tr></table>",
            "<table><tr><td>条件</td><td>结果</td></tr><tr><td>缺列</td></tr></table>",
            '<table><tr><td rowspan="0">条件</td><td>结果</td></tr></table>',
            '<table><tr><td rowspan="9">条件</td><td>结果</td></tr></table>',
        ]
        for html in cases:
            with self.subTest(html=html), self.assertRaises(ValueError):
                parse_table(BeautifulSoup(html, "html.parser").table, ["条件", "结果"])


if __name__ == "__main__":
    unittest.main()
