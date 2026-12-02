"""验证材料检查能盘点结构，并拒绝损坏文件和越界路径。"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inspect_materials import inspect_source  # noqa: E402


class MaterialInspectionTests(unittest.TestCase):
    # 功能：创建包含表格、图片及范围信息的独立采集样例。
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.html = (
            '<div id="pdfContainer"><div class="contxt">'
            '<div class="help-tit1">测试政策</div><p>适用范围：自营。</p>'
            '<table><tr><td colspan="2">说明</td></tr></table>'
            '<p>流程：</p><img src="/flow.jpg"></div></div>'
        )
        self.raw = self.html.encode("utf-8")
        (self.root / "page.html").write_bytes(self.raw)
        self.source = {
            "source_id": "test",
            "title": "测试政策",
            "url": "https://help.jd.com/test",
            "latest_record": "record.json",
            "seller_type": "self_operated",
            "product_category": None,
        }
        self.record = {
            "raw_path": "page.html",
            "sha256": hashlib.sha256(self.raw).hexdigest(),
            "byte_count": len(self.raw),
            "http_status": 200,
            "encoding": "utf-8",
            "source": {"source_id": "test"},
            "requested_url": self.source["url"],
            "final_url": self.source["url"],
        }
        (self.root / "record.json").write_text(json.dumps(self.record))

    # 功能：检查表格合并信息、图片地址和未知有效期被如实保存。
    def test_structure_inventory(self):
        result = inspect_source(self.root, self.source)
        self.assertEqual(result["technical_status"], "passed")
        self.assertEqual(result["tables"][0]["merged_cells"], 1)
        self.assertEqual(result["images"][0]["url"], "https://help.jd.com/flow.jpg")
        self.assertFalse(result["effective_date_confirmed"])

    # 功能：检查文件变化、标题不符和路径越界不会被误报为通过。
    def test_invalid_materials(self):
        (self.root / "page.html").write_bytes(b"modified")
        self.assertEqual(inspect_source(self.root, self.source)["technical_status"], "failed")
        (self.root / "page.html").write_bytes(self.raw)
        source = {**self.source, "title": "错误标题"}
        self.assertEqual(inspect_source(self.root, source)["technical_status"], "failed")
        source = {**self.source, "latest_record": "../outside.json"}
        self.assertEqual(inspect_source(self.root, source)["technical_status"], "failed")


if __name__ == "__main__":
    unittest.main()
