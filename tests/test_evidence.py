"""验证证据追溯、必要上下文展开与错误阻断。"""

import hashlib
import tempfile
import unittest
from pathlib import Path

from scope_rag.generation.evidence import assemble_evidence


class EvidenceTests(unittest.TestCase):
    # 功能：创建可控原文及两个具备依赖关系的片段。
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.body = "共同条件。\n通用规则。\n具体限制。"
        (self.root / "body.txt").write_bytes(self.body.encode("utf-8"))
        self.chunks = []
        for key, text, required in [("A", "通用规则。", ["B"]), ("B", "具体限制。", [])]:
            start = self.body.index(text)
            self.chunks.append(
                {
                    "chunk_id": key,
                    "title": "测试政策",
                    "section": key,
                    "scope": {"seller_type": "self_operated"},
                    "required_context_ids": required,
                    "text": text,
                    "body_path": "body.txt",
                    "body_sha256": hashlib.sha256(self.body.encode("utf-8")).hexdigest(),
                    "source_span": {"start": start, "end": start + len(text)},
                    "context_spans": [{"start": 0, "end": len("共同条件。")}],
                    "source_url": "https://example.com/policy",
                }
            )
        self.result = {"hits": [{"chunk_id": "A"}], "filters": {"seller_type": "self_operated"}}

    # 功能：验证依赖展开、引用编号、共同条件和重复片段去重。
    def test_expansion_and_citations(self):
        self.result["hits"].append({"chunk_id": "B"})
        result = assemble_evidence(self.result, self.chunks, self.root)
        self.assertEqual([e["chunk_id"] for e in result["evidence"]], ["A", "B"])
        self.assertEqual([e["citation_id"] for e in result["evidence"]], ["E1", "E2"])
        self.assertIn("共同条件。", result["context"])
        self.assertIn("具体限制。", result["context"])

    # 功能：验证缺少必要上下文或原文变化时不能继续组装。
    def test_missing_dependency_and_changed_source(self):
        with self.assertRaises(ValueError):
            assemble_evidence(self.result, self.chunks[:1], self.root)
        (self.root / "body.txt").write_text("被修改")
        with self.assertRaises(ValueError):
            assemble_evidence(self.result, self.chunks, self.root)

    # 功能：验证范围不符、循环依赖会阻断，空检索结果明确无证据。
    def test_scope_cycle_and_empty(self):
        self.result["filters"] = {"seller_type": "third_party"}
        with self.assertRaises(ValueError):
            assemble_evidence(self.result, self.chunks, self.root)
        self.result["filters"] = {}
        self.chunks[1]["required_context_ids"] = ["A"]
        with self.assertRaises(ValueError):
            assemble_evidence(self.result, self.chunks, self.root)
        self.assertEqual(assemble_evidence({"hits": []}, [], self.root)["status"], "no_evidence")


if __name__ == "__main__":
    unittest.main()
