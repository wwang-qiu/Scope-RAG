"""Milvus关键范围、审核隔离与异常返回检查，不需要数据库服务。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scope_rag.retrieval.milvus_store import MilvusPolicyStore, scope_filter


class MilvusStoreTests(unittest.TestCase):
    # 功能：构造待审核块和模拟客户端，检查过滤与模型调用方式。
    def setUp(self):
        self.chunk = {
            "chunk_id": "c1",
            "text": "测试",
            "scope": {"seller_type": "self_operated", "product_category": "automotive"},
            "index_admission_approved": False,
        }
        self.bundle = SimpleNamespace(
            collection="test",
            digest="snapshot",
            manifest={"model": {"name": "test"}, "dimension": 2},
            by_id={"c1": self.chunk},
        )
        self.client = Mock()
        self.client.search.return_value = [
            [
                {
                    "distance": 0.9,
                    "entity": {"chunk_id": "c1", "metadata": self.chunk, "snapshot": "snapshot"},
                }
            ]
        ]
        self.encoder = Mock(manifest={"name": "test"})
        self.encoder.encode.return_value = np.array([[1, 0]], dtype=np.float32)
        self.store = MilvusPolicyStore(self.bundle, client=self.client)

    # 功能：默认审核过滤启用，特殊字符被引号转义，缺少范围时拒绝检索。
    def test_scope_filter(self):
        self.assertIn("index_admission_approved == true", scope_filter("self", "auto"))
        self.assertNotIn("index_admission_approved", scope_filter("self", "auto", True))
        self.assertIn('\\"', scope_filter('self" or true', "auto"))
        with self.assertRaises(ValueError):
            scope_filter("", "auto")

    # 功能：开发模式允许候选块，默认模式即使服务错误返回候选也会拒绝。
    def test_candidate_admission_and_query_encoding(self):
        result = self.store.search(
            "轮胎", self.encoder, "self_operated", "automotive", allow_candidates=True
        )
        self.assertEqual(result["hits"][0]["chunk_id"], "c1")
        self.encoder.encode.assert_called_with(["轮胎"], is_query=True)
        with self.assertRaises(ValueError):
            self.store.search("轮胎", self.encoder, "self_operated", "automotive")

    # 功能：拒绝跨范围结果、模型变化、非法查询和向量，避免静默误检索。
    def test_fail_closed(self):
        for top_k in [0, True, 101]:
            with self.assertRaises(ValueError):
                self.store.search("轮胎", self.encoder, "self_operated", "automotive", top_k)
        with self.assertRaises(ValueError):
            self.store.search(
                "轮胎", self.encoder, "self_operated", "computer", allow_candidates=True
            )
        self.encoder.manifest = {"name": "different"}
        with self.assertRaises(ValueError):
            self.store.search("轮胎", self.encoder, "self_operated", "automotive")
        self.encoder.manifest = {"name": "test"}
        self.encoder.encode.return_value = np.array([[np.nan, 0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            self.store.search("轮胎", self.encoder, "self_operated", "automotive")

    # 功能：没有符合审核和范围的证据时返回空结果，不绕过条件再次搜索。
    def test_empty_result(self):
        self.client.search.return_value = [[]]
        result = self.store.search("轮胎", self.encoder, "self_operated", "automotive")
        self.assertEqual(result["status"], "no_eligible_evidence")
        self.assertEqual(self.client.search.call_count, 1)

    # 功能：正文元数据都正确时，仍拒绝与知识块绑定错误的数据库向量。
    def test_verify_detects_wrong_vector_binding(self):
        self.bundle.chunks = [self.chunk]
        self.bundle.vectors = np.array([[1, 0]], dtype=np.float32)
        self.bundle.manifest["row_to_chunk_id"] = ["c1"]
        row = {
            "chunk_id": "c1",
            "text": "测试",
            "metadata": self.chunk,
            "snapshot": "snapshot",
            "vector": [1, 0],
        }
        self.client.query.return_value = [row]
        self.store.verify()
        row["vector"] = [0, 1]
        with self.assertRaises(ValueError):
            self.store.verify()
