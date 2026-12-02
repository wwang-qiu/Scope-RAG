"""混合检索的排名融合、范围隔离和候选准入回归检查。"""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from scope_rag.retrieval.hybrid import HybridPolicySearch, fuse, lexical_tokens


class HybridTests(unittest.TestCase):
    # 功能：确保两路分数量纲不同不影响RRF，重复ID不会获得额外分数。
    def test_rrf_uses_rank_and_deduplicates(self):
        a = {"chunk_id": "a", "score": 999, "text": "a"}
        b = {"chunk_id": "b", "score": 0.9, "text": "b"}
        source = deepcopy(a)
        result = fuse({"bm25": [a, a, b], "dense": [b]}, 60)
        self.assertEqual(result[0]["chunk_id"], "b")
        self.assertAlmostEqual(result[1]["score"], 1 / 61)
        self.assertEqual(a, source)
        self.assertEqual(result[0]["score_type"], "rrf")
        with self.assertRaises(ValueError):
            fuse({}, 0)

    # 功能：构造不同品类、审核状态的语料，避免靠单条数据镜像实现验证。
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": str(i),
                "text": text,
                "scope": {"seller_type": "self_operated", "product_category": category},
                "index_admission_approved": approved,
            }
            for i, (text, category, approved) in enumerate(
                [
                    ("轮胎安装后不支持无理由退货", "automotive", False),
                    ("电脑包装建议保留15天", "computer", True),
                    ("汽车用品包装保留15天", "automotive", True),
                ]
            )
        ]
        self.store = Mock(bundle=SimpleNamespace(chunks=self.chunks), collection="candidate")
        self.hybrid = HybridPolicySearch(self.store)

    # 功能：范围过滤在关键词Top-K之前执行，切换审核模式不能复用错误范围的缓存。
    def test_lexical_scope_and_admission(self):
        hits = self.hybrid.lexical("轮胎", "self_operated", "automotive", True)
        self.assertEqual([h["chunk_id"] for h in hits], ["0"])
        self.assertEqual(self.hybrid.lexical("轮胎", "self_operated", "automotive", False), [])
        self.assertEqual(self.hybrid.lexical("轮胎", "self_operated", "computer", True), [])
        self.assertEqual(self.hybrid.lexical("zzznomatch", "self_operated", "automotive", True), [])

    # 功能：使用同一问题调用两路，融合结果保留诊断信息；数据库错误不被词法结果掩盖。
    def test_search_and_fail_closed(self):
        self.store.search.return_value = {"hits": [], "filter": "scope"}
        result = self.hybrid.search(
            "轮胎", Mock(), "self_operated", "automotive", allow_candidates=True
        )
        self.assertEqual(result["hits"][0]["chunk_id"], "0")
        self.assertIn("bm25", result["hits"][0]["retrieval_branches"])
        self.store.search.side_effect = ValueError("model mismatch")
        with self.assertRaises(ValueError):
            self.hybrid.search("轮胎", Mock(), "self_operated", "automotive")

    # 功能：中文商品词和英文产品名可被分词，标点不会成为检索词。
    def test_tokenizer(self):
        tokens = lexical_tokens("轮胎，Windows 11！")
        self.assertIn("轮胎", tokens)
        self.assertIn("windows", tokens)
        self.assertNotIn("，", tokens)
