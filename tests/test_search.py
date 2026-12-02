"""用可控向量验证排序、映射和范围过滤，不把模型效果当单元测试。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scope_rag.retrieval.search import VectorSearch


class FakeEncoder:
    manifest = {"name": "test-model"}

    # 功能：返回已知方向的问题向量，以便独立验证检索计算。
    def encode(self, texts, *, is_query=False):
        assert is_query
        vector = np.zeros((1, 512), dtype=np.float32)
        vector[0, 0] = 1
        return vector


class SearchTests(unittest.TestCase):
    # 功能：创建独立临时索引，片段顺序故意不同于向量映射顺序。
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        chunks = [
            {"chunk_id": "B", "scope": {"seller_type": "third_party"}},
            {"chunk_id": "A", "scope": {"seller_type": "self_operated"}},
        ]
        (self.folder / "chunks.json").write_text(json.dumps({"chunks": chunks}))
        vectors = np.zeros((2, 512), dtype=np.float32)
        vectors[0, :2] = [0.6, 0.8]
        vectors[1, 0] = 1
        np.save(self.folder / "embeddings.npy", vectors)
        self.manifest = {
            "model": FakeEncoder.manifest,
            "row_to_chunk_id": ["A", "B"],
            "dimension": 512,
            "chunk_count": 2,
            "chunks_sha256": hashlib.sha256((self.folder / "chunks.json").read_bytes()).hexdigest(),
            "vectors_sha256": hashlib.sha256(
                (self.folder / "embeddings.npy").read_bytes()
            ).hexdigest(),
        }
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest))
        self.searcher = VectorSearch(self.folder, FakeEncoder())

    # 功能：检查按相似度排序，并由行号映射而不是片段列表顺序取内容。
    def test_rank_and_mapping(self):
        hits = self.searcher.search("问题", top_k=8)["hits"]
        self.assertEqual([hit["chunk_id"] for hit in hits], ["B", "A"])
        self.assertAlmostEqual(hits[0]["score"], 1)
        self.assertAlmostEqual(hits[1]["score"], 0.6)

    # 功能：检查过滤先于top-k，不允许高分的不适用范围挤掉合适证据。
    def test_filter_before_topk(self):
        hits = self.searcher.search("问题", top_k=1, filters={"seller_type": "self_operated"})[
            "hits"
        ]
        self.assertEqual(hits[0]["chunk_id"], "A")
        self.assertEqual(self.searcher.search("问题", filters={"platform": "unknown"})["hits"], [])

    # 功能：检查空问题、非法top-k以及损坏的索引不能被接受。
    def test_invalid_inputs_and_index(self):
        for question, top_k in [(" ", 3), ("问题", 0)]:
            with self.assertRaises(ValueError):
                self.searcher.search(question, top_k)
        (self.folder / "chunks.json").write_text("{}")
        with self.assertRaises(ValueError):
            VectorSearch(self.folder, FakeEncoder())


if __name__ == "__main__":
    unittest.main()
