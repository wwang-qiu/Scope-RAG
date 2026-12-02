"""检查跨品类通用来源不会放开未知范围、混合商家或其他具体品类。"""

import unittest

from scope_rag.retrieval.milvus_store import scope_filter
from scope_rag.retrieval.scope_rules import scope_matches


class ScopeRulesTests(unittest.TestCase):
    # 功能：已登记来源可以跨品类匹配，商家隔离和具体品类限制仍然保留。
    def test_general_source_is_explicit(self):
        chunk = {
            "source_id": "jd_third_party_seven_days",
            "scope": {"seller_type": "third_party", "product_category": None},
        }
        self.assertTrue(scope_matches(chunk, "third_party", "computer"))
        self.assertFalse(scope_matches(chunk, "self_operated", "computer"))
        chunk["scope"]["product_category"] = "automotive"
        self.assertFalse(scope_matches(chunk, "third_party", "computer"))

    # 功能：未登记的空品类和混合来源不得被视为通用来源。
    def test_unknown_and_mixed_stay_blocked(self):
        for sid in ("unknown", "jd_refund_timing"):
            self.assertFalse(
                scope_matches(
                    {
                        "source_id": sid,
                        "scope": {"seller_type": "third_party", "product_category": None},
                    },
                    "third_party",
                    "computer",
                )
            )

    # 功能：向量过滤的通用分支仍受商家与审核开关限制。
    def test_filter_keeps_admission_gate(self):
        expression = scope_filter("third_party", "computer")
        self.assertIn("jd_third_party_seven_days", expression)
        self.assertIn("index_admission_approved == true", expression)
        self.assertNotIn("jd_third_party_seven_days", scope_filter("self_operated", "computer"))
