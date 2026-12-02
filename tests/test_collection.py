"""批量采集控制流测试，使用临时目录和模拟下载，不访问网站。"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_policy  # noqa: E402


class CollectionTests(unittest.TestCase):
    # 功能：验证有效快照复用、单篇失败继续、报告状态准确。
    def test_batch_reuse_and_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data/sources").mkdir(parents=True)
            raw = root / "data/raw/a"
            raw.mkdir(parents=True)
            (raw / "page.html").write_bytes(b"original")
            (raw / "record.json").write_text(
                json.dumps(
                    {
                        "raw_path": "data/raw/a/page.html",
                        "sha256": hashlib.sha256(b"original").hexdigest(),
                    }
                )
            )
            sources = [
                {
                    "source_id": "a",
                    "title": "A",
                    "selection_status": "selected",
                    "latest_record": "data/raw/a/record.json",
                },
                {"source_id": "b", "title": "B", "selection_status": "selected"},
                {"source_id": "c", "title": "C", "selection_status": "selected"},
                {"source_id": "d", "title": "D", "selection_status": "candidate"},
            ]
            (root / "data/sources/sources.json").write_text(json.dumps({"sources": sources}))

            # 功能：模拟单篇失败与下一篇成功。
            def download(source_id):
                if source_id == "b":
                    raise ValueError("模拟页面不符合预期")
                return root / "data/raw/c/snapshot"

            with (
                patch.object(collect_policy, "__file__", str(root / "scripts/collect_policy.py")),
                patch.object(collect_policy, "collect", side_effect=download) as mock,
            ):
                report = collect_policy.collect_all()
            self.assertEqual((report["reused"], report["failed"], report["downloaded"]), (1, 1, 1))
            self.assertEqual([call.args[0] for call in mock.call_args_list], ["b", "c"])
            self.assertEqual((raw / "page.html").read_bytes(), b"original")
            self.assertEqual(len(list((root / "evaluation/reports").glob("collection_*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
