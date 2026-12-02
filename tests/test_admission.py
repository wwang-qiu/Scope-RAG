"""审核完成不等于冲突和未知范围也自动通过。"""

import unittest
from copy import deepcopy

from scope_rag.ingestion.admission import apply_admission


class AdmissionTests(unittest.TestCase):
    # 功能：同一已审核来源中的正常条款可用，冲突、截断和未知品类单独隔离。
    def test_per_chunk_admission(self):
        base = {
            "source_id": "s1",
            "scope": {"seller_type": "self_operated", "product_category": "computer"},
            "text": "规则",
            "review_status": "pending",
            "required_parent_ids": [],
            "conflict_ids": [],
        }
        chunks = [deepcopy(base) for _ in range(4)]
        chunks[1]["conflict_ids"] = ["C01"]
        chunks[2]["text"] = "条件〔原图文字截断〕"
        chunks[3]["scope"]["product_category"] = None
        apply_admission(chunks, [], {"s1"})
        self.assertEqual(
            [c["index_admission_approved"] for c in chunks], [True, False, False, False]
        )
        self.assertEqual(chunks[0]["review_status"], "user_reviewed_current_snapshot")

    # 功能：明确通用来源可准入，缺失人工确认仍不能准入。
    def test_general_source_and_missing_review(self):
        chunk = {
            "source_id": "jd_third_party_seven_days",
            "scope": {"seller_type": "third_party", "product_category": None},
            "text": "规则",
            "required_parent_ids": [],
        }
        apply_admission([chunk], [], set())
        self.assertFalse(chunk["index_admission_approved"])
        apply_admission([chunk], [], {chunk["source_id"]})
        self.assertTrue(chunk["index_admission_approved"])

    # 功能：不能绕过必需父上下文的缺失或截断。
    def test_parent_is_checked(self):
        chunk = {
            "source_id": "s1",
            "scope": {"seller_type": "self_operated", "product_category": "computer"},
            "text": "规则",
            "required_parent_ids": ["p1"],
        }
        apply_admission([chunk], [], {"s1"})
        self.assertFalse(chunk["index_admission_approved"])
        apply_admission(
            [chunk], [{"parent_id": "p1", "source_id": "s1", "text": "〔原图文字截断〕"}], {"s1"}
        )
        self.assertFalse(chunk["index_admission_approved"])
