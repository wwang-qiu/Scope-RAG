"""V2证据包的必要条件、审核隔离、冲突阻断和预算完整性测试。"""

import hashlib
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from scope_rag.generation.evidence_v2 import assemble_policy_evidence


class EvidenceV2Tests(unittest.TestCase):
    # 功能：构造两个依赖同一共享条件的逻辑行，以及对应的可验证原文。
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        raw = "表格原文\r\n".encode()
        (self.root / "body.md").write_bytes(raw)
        self.parents = {
            "shared": {
                "parent_id": "shared",
                "source_id": "s1",
                "text": "必须保持包装完好。",
                "locator": {"cell_ids": ["c1"]},
            }
        }
        self.chunks = {}
        for cid in ["a", "b"]:
            text = "退款项目：" + cid
            self.parents[cid] = {"source_id": "s1", "text": text}
            self.chunks[cid] = {
                "chunk_id": cid,
                "source_id": "s1",
                "title": "测试政策",
                "section": "表格",
                "text": text,
                "source_url": "https://example.com",
                "scope": {"seller_type": "self_operated", "product_category": "auto"},
                "body_path": "body.md",
                "body_sha256": hashlib.sha256(raw).hexdigest(),
                "locator": {"block_id": "block1", "preview_span": {"start": 0, "end": 4}},
                "complete_unit_id": cid,
                "unit_span": {"start": 0, "end": len(text)},
                "required_parent_ids": ["shared"],
                "review_status": "pending",
                "index_admission_approved": False,
                "conflict_ids": [],
                "source_information_gaps": [],
            }
        self.bundle = SimpleNamespace(by_id=self.chunks, parents=self.parents)

    # 功能：从当前快照构造真实命中副本，允许每个用例改变关键参数。
    def assemble(self, **kwargs):
        options = {
            "seller_type": "self_operated",
            "category": "auto",
            "count_tokens": len,
            "allow_candidates": True,
            "max_reference_tokens": 10000,
        }
        options.update(kwargs)
        result = {"hits": [deepcopy(self.chunks[c]) for c in ["a", "b", "a"]]}
        return assemble_policy_evidence(result, self.bundle, self.root, **options)

    # 功能：共享父条件只存一次，两个引用都可解析，重复命中不产生重复证据。
    def test_shared_parent_and_dedup(self):
        result = self.assemble()
        self.assertEqual([e["citation_id"] for e in result["evidence"]], ["E1", "E2"])
        self.assertEqual(len(result["parents"]), 1)
        self.assertTrue(all(e["required_context_ids"] == ["P1"] for e in result["evidence"]))
        self.assertTrue(result["development_only"])
        self.assertFalse(result["semantic_sufficiency_verified"])

    # 功能：待审核、冲突、截断来源不能默认当作正常可用证据。
    def test_admission_conflict_and_gap(self):
        self.assertEqual(self.assemble(allow_candidates=False)["evidence"], [])
        self.chunks["a"]["conflict_ids"] = ["C01"]
        result = self.assemble()
        self.assertEqual([e["chunk_id"] for e in result["evidence"]], ["b"])
        self.assertEqual(result["skipped"][0]["reason"], "unresolved_policy_conflict")
        self.chunks["b"]["text"] += "〔原图文字截断〕"
        self.assertEqual(self.assemble()["status"], "insufficient_evidence")

    # 功能：预算不足必须整条跳过，不能留下缺少条件的证据或孤立父上下文。
    def test_atomic_budget(self):
        result = self.assemble(max_chars=50)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["parents"], [])
        self.assertEqual(result["context"], "")
        full = self.assemble()
        count = full["budget"]["reference_token_count"]
        self.assertGreater(count, 0)
        self.assertLessEqual(count, full["budget"]["max_reference_tokens"])

    # 功能：来源变更、缺失父条件或跨来源关系必须报错，不继续组装。
    def test_source_and_parent_integrity(self):
        self.parents["shared"]["source_id"] = "different"
        with self.assertRaises(ValueError):
            self.assemble()
        self.parents["shared"]["source_id"] = "s1"
        (self.root / "body.md").write_text("变更", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.assemble()

    # 功能：缺少范围返回澄清，错误范围阻断，空候选明确无证据。
    def test_scope_and_empty(self):
        self.assertEqual(self.assemble(category=None)["status"], "needs_clarification")
        with self.assertRaises(ValueError):
            self.assemble(category="computer")
        result = assemble_policy_evidence(
            {"hits": []},
            self.bundle,
            self.root,
            seller_type="self_operated",
            category="auto",
            count_tokens=len,
        )
        self.assertEqual(result["status"], "insufficient_evidence")
