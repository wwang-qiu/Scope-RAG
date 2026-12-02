"""重排分数、候选边界及失败分支检查，不下载模型。"""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch, rank_candidates


class RerankerTests(unittest.TestCase):
    # 功能：证明负logit同样参与排序，旧分数和元数据不被修改，同分保持原序。
    def test_rank_and_preserve(self):
        hits = [
            {"chunk_id": str(i), "rank": i + 1, "score": 0.03, "metadata": {"source": str(i)}}
            for i in range(3)
        ]
        original = deepcopy(hits)
        result = rank_candidates(hits, [-5, -1, -1])
        self.assertEqual([h["chunk_id"] for h in result], ["1", "2", "0"])
        self.assertEqual(result[0]["pre_rerank_rank"], 2)
        self.assertEqual(hits, original)
        for scores in [[1], [1, np.nan, 2]]:
            with self.assertRaises(ValueError):
                rank_candidates(hits, scores)

    # 功能：使用假ONNX会话核对成对编码、动态补齐和分数数量；超长输入必须拒绝。
    def test_pair_encoding_and_budget(self):
        reranker = BgeCrossEncoder.__new__(BgeCrossEncoder)
        reranker.manifest = {"max_pair_tokens": 8}
        reranker.batch_size, reranker.pad_id = 2, 1
        reranker.inputs = {"input_ids", "attention_mask"}
        reranker.tokenizer = Mock()
        reranker.tokenizer.encode_batch.return_value = [
            SimpleNamespace(ids=[0, 3, 2], attention_mask=[1, 1, 1], type_ids=[0, 0, 0]),
            SimpleNamespace(ids=[0, 4], attention_mask=[1, 1], type_ids=[0, 0]),
        ]
        reranker.session = Mock()
        reranker.session.run.return_value = [np.array([[2], [-2]], dtype=np.float32)]
        self.assertEqual(reranker.score("问题", ["甲", "乙"]), [2, -2])
        reranker.tokenizer.encode_batch.assert_called_with([("问题", "甲"), ("问题", "乙")])
        arrays = reranker.session.run.call_args.args[1]
        self.assertEqual(arrays["input_ids"].tolist(), [[0, 3, 2], [0, 4, 1]])
        reranker.manifest["max_pair_tokens"] = 2
        with self.assertRaises(ValueError):
            reranker.score("问题", ["甲", "乙"])

    # 功能：只重排检索返回集合，不改变范围或准入参数，模型错误不能悄悄降级。
    def test_pipeline_contract(self):
        retriever = Mock(recall_k=20, bundle=object(), collection="candidate")
        hits = [
            {"chunk_id": "a", "rank": 1, "score": 0.01, "retrieval_text": "甲"},
            {"chunk_id": "b", "rank": 2, "score": 0.02, "retrieval_text": "乙"},
        ]
        retriever.search.return_value = {"hits": hits, "config": {}, "filter": "scope"}
        reranker = Mock(manifest={"model_id": "test"})
        reranker.score.return_value = [0, 2]
        search = RerankedPolicySearch(retriever, reranker)
        result = search.search("问题", None, "self", "computer", 1, True)
        retriever.search.assert_called_with("问题", None, "self", "computer", 10, True)
        self.assertEqual(result["hits"][0]["chunk_id"], "b")
        self.assertEqual(result["filter"], "scope")
        reranker.score.side_effect = ValueError("model unavailable")
        with self.assertRaises(ValueError):
            search.search("问题", None, "self", "computer", 1, True)
