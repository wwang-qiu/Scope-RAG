"""纯文字代表解析的顺序、条件、结构及失败分支验证。"""

import unittest

from scope_rag.ingestion.html_text import parse_text_html


class HtmlTextTests(unittest.TestCase):
    # 功能：兼容标题冒号排版差异，仍拒绝将普通加粗正文、行内加粗误判为标题。
    def test_heading_colon_spacing(self):
        for label in ["注意事项 ：", "注意事项: ", "注意事项\u00a0："]:
            html = (
                '<div id="pdfContainer"><div class="contxt">'
                '<div class="help-tit1">测试政策</div>'
                f"<p><strong>{label}</strong></p>"
                "<p><strong>安装后不支持无理由退货。</strong></p>"
                "<p><strong>注意事项 ：</strong>请保留包装。</p>"
                "</div></div>"
            )
            result = parse_text_html(html, "测试政策")
            self.assertEqual(result["blocks"][1]["type"], "heading")
            self.assertEqual(result["blocks"][2]["type"], "paragraph")
            self.assertEqual(result["blocks"][3]["type"], "paragraph")
            for block in result["blocks"]:
                span = block["preview_span"]
                self.assertEqual(result["preview"][span["start"] : span["end"]], block["text"])

    # 功能：构造带嵌套行内标签、列表和标题的纯文字网页样例。
    def setUp(self):
        self.html = (
            '<nav>导航</nav><div id="pdfContainer"><div class="contxt">'
            '<div class="help-tit1">测试政策</div>'
            "<p><strong>1、退货规则</strong></p>"
            "<p><span>不支持</span><span>无理由退货</span>；以详情页为准。<br>注：需保持完好。</p>"
            "<ul><li>条件甲<ul><li>子条件乙</li></ul></li><li>条件丙</li></ul>"
            '<p><a href="https://example.com">相关说明</a></p>'
            '<p><span data-copy="不应该提取的属性文字"></span></p>'
            "</div></div><footer>页脚</footer>"
        )

    # 功能：检查文字不断词、不重复，预览位置正确且标题层级保留。
    def test_structure_and_coverage(self):
        result = parse_text_html(self.html, "测试政策")
        self.assertEqual(result["checks"]["visible_text_coverage"], "passed_ignoring_whitespace")
        preview = result["preview"]
        self.assertIn("不支持无理由退货；以详情页为准。\n注：需保持完好。", preview)
        self.assertEqual(preview.count("条件甲"), 1)
        self.assertLess(preview.index("条件甲"), preview.index("子条件乙"))
        self.assertNotIn("导航", preview)
        self.assertNotIn("不应该提取的属性文字", preview)
        self.assertEqual(result["blocks"][1]["heading_level"], 2)
        for block in result["blocks"]:
            span = block["preview_span"]
            self.assertEqual(preview[span["start"] : span["end"]], block["text"])
        links = [link for block in result["blocks"] for link in block["links"]]
        self.assertEqual(links[0]["href"], "https://example.com")

    # 功能：检查显式章节层级覆盖旧规则，具体编号条款不被误判。
    def test_explicit_heading_levels(self):
        html = self.html.replace(
            "<p><strong>1、退货规则</strong></p>",
            "<p>一、服务：</p><p><strong>1、注意事项</strong></p>"
            "<p>1) 无质量问题不支持退换货。</p><p>二、运费：</p>",
        )
        result = parse_text_html(
            html,
            "测试政策",
            heading_levels={"一、服务：": 2, "1、注意事项": 3, "二、运费：": 2},
        )
        blocks = {block["text"]: block for block in result["blocks"]}
        self.assertEqual(blocks["一、服务："]["heading_level"], 2)
        self.assertEqual(blocks["1、注意事项"]["heading_level"], 3)
        self.assertEqual(blocks["二、运费："]["heading_level"], 2)
        self.assertEqual(blocks["1) 无质量问题不支持退换货。"]["type"], "paragraph")
        for block in result["blocks"]:
            span = block["preview_span"]
            self.assertEqual(result["preview"][span["start"] : span["end"]], block["text"])
        with self.assertRaises(ValueError):
            parse_text_html(html, "测试政策", heading_levels={"一、服务：": 1})

    # 功能：识别完整加粗的中文章节和常用小标题，避免误标正文和行内标签。
    def test_chinese_and_named_headings(self):
        html = self.html.replace(
            "<p><strong>1、退货规则</strong></p>",
            "<p><strong>第一条 商品完好说明</strong></p>"
            "<p><b>一、服务介绍</b></p>"
            "<p><strong>注意事项：</strong></p>"
            "<p><strong>第五条 </strong><strong>政策说明</strong></p>"
            "<p><strong>适用范围：</strong>手机、数码、IT等</p>"
            "<p><strong>手机端：</strong>登录后提交申请。</p>"
            "<p>第一条 商品完好说明（普通正文）</p>"
            "<p>1.商品质量问题。</p>"
            "<p><strong>不支持无理由退货。</strong></p>",
        )
        result = parse_text_html(html, "测试政策")
        blocks = {block["text"]: block for block in result["blocks"]}
        for title in ["第一条 商品完好说明", "一、服务介绍", "注意事项：", "第五条 政策说明"]:
            self.assertEqual(blocks[title]["type"], "heading")
            self.assertEqual(blocks[title]["heading_level"], 2)
        for text in [
            "适用范围：手机、数码、IT等",
            "手机端：登录后提交申请。",
            "第一条 商品完好说明（普通正文）",
            "1.商品质量问题。",
            "不支持无理由退货。",
        ]:
            self.assertEqual(blocks[text]["type"], "paragraph")
        explicit = parse_text_html(html, "测试政策", heading_levels={"注意事项：": 3})
        note = next(block for block in explicit["blocks"] if block["text"] == "注意事项：")
        self.assertEqual(note["heading_level"], 3)

    # 功能：图片占位保持嵌套DOM顺序，且不丢失或重复图片前后的链接。
    def test_image_placeholders_and_link_order(self):
        html = self.html.replace(
            "<p><strong>1、退货规则</strong></p>",
            '<p><a href="/before">图前</a><span><img src="/a.png" alt="表格"></span>'
            '<a href="/after">图后</a><img src="/b.png"></p>',
        )
        result = parse_text_html(html, "测试政策", allow_images=True)
        images = [block for block in result["blocks"] if block["type"] == "image"]
        self.assertEqual([b["image"]["src"] for b in images], ["/a.png", "/b.png"])
        self.assertEqual([b["image"]["number"] for b in images], [1, 2])
        self.assertTrue(all(b["source_text"] == "" for b in images))
        preview = result["preview"]
        self.assertLess(preview.index("图前"), preview.index("[图片1"))
        self.assertLess(preview.index("[图片1"), preview.index("图后"))
        self.assertLess(preview.index("图后"), preview.index("[图片2"))
        links = [link["href"] for block in result["blocks"] for link in block["links"]]
        self.assertEqual(links, ["/before", "/after", "https://example.com"])
        for block in result["blocks"]:
            span = block["preview_span"]
            self.assertEqual(preview[span["start"] : span["end"]], block["text"])
        with self.assertRaises(ValueError):
            parse_text_html(
                html.replace('<img src="/b.png">', "<iframe></iframe>"),
                "测试政策",
                allow_images=True,
            )

    # 功能：检查表格和图片不能被纯文字解析器静默忽略。
    def test_non_text_rejected(self):
        for fragment in ('<img src="x.png">', "<table><tr><td>表格</td></tr></table>"):
            with self.assertRaises(ValueError):
                parse_text_html(
                    self.html.replace("<p><strong>", fragment + "<p><strong>", 1),
                    "测试政策",
                )

    # 功能：检查正文缺失、重复或标题不匹配时停止处理。
    def test_invalid_region_or_title(self):
        for html, title in [
            ("<p>错误页</p>", "测试政策"),
            (self.html, "其他政策"),
            (self.html + self.html, "测试政策"),
        ]:
            with self.assertRaises(ValueError):
                parse_text_html(html, title)


if __name__ == "__main__":
    unittest.main()
