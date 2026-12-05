"""评测设施重构的边界测试；使用假模型，不产生API调用费用。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np

from scope_rag.evaluation_support import (
    ExactReferenceStore,
    JudgeClient,
    exclusive_review,
    verified_historical_path,
)


class EvaluationSupportTests(unittest.TestCase):
    def test_exact_search_keeps_scope_admission_and_query_cache(self):
        """高相似度的异类和隔离块不能挤入正常候选；编码缓存不改变准入。"""
        chunks = [
            {
                "chunk_id": str(i),
                "scope": {"seller_type": "self_operated", "product_category": category},
                "index_admission_approved": approved,
            }
            for i, (category, approved) in enumerate(
                [("computer", True), ("automotive", False), ("automotive", True)]
            )
        ]
        bundle = SimpleNamespace(
            collection="test",
            chunks=chunks,
            vectors=np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8]]),
            manifest={"model": {"id": "bge"}},
        )
        encoder = Mock(manifest={"id": "bge"})
        encoder.encode.return_value = np.array([[1.0, 0.0]])
        store = ExactReferenceStore(bundle)
        normal = store.search("tire", encoder, "self_operated", "automotive")
        candidates = store.search(
            "tire", encoder, "self_operated", "automotive", allow_candidates=True
        )
        self.assertEqual([h["chunk_id"] for h in normal["hits"]], ["2"])
        self.assertEqual([h["chunk_id"] for h in candidates["hits"]], ["1", "2"])
        self.assertEqual(encoder.encode.call_count, 1)

    def test_model_mismatch_fails_before_encoding(self):
        """不同编码空间不能混入相同检索评测。"""
        store = ExactReferenceStore(SimpleNamespace(collection="test", manifest={"model": "a"}))
        encoder = Mock(manifest="b")
        with self.assertRaises(ValueError):
            store.search("question", encoder, "self_operated", "automotive")
        encoder.encode.assert_not_called()

    def test_lock_blocks_duplicate_run_and_cleans_after_failure(self):
        """并发评测不能重复付费；失败退出也应释放本次锁。"""
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with exclusive_review(out):
                    with self.assertRaises(FileExistsError):
                        with exclusive_review(out):
                            self.fail("duplicate run entered")
                    raise RuntimeError("intentional")
            self.assertFalse((out / ".review.lock").exists())
            with exclusive_review(out):
                self.assertTrue((out / ".review.lock").exists())

    def test_judge_keeps_budget_and_usage_without_secret_diagnostics(self):
        """公共客户端沿用2048输出预算与用量统计，诊断不包含凭证。"""
        sent = []

        def respond(request):
            sent.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                },
            )

        client = JudgeClient("test-placeholder", transport=httpx.MockTransport(respond))
        self.assertEqual(client._request_content([], task="review"), "{}")
        self.assertEqual(sent[0]["max_tokens"], 2048)
        self.assertFalse(sent[0]["stream"])
        self.assertEqual(client.call_count, 1)
        self.assertEqual(client.last_usage["total_tokens"], 5)
        self.assertNotIn("test-placeholder", json.dumps(client.last_diagnostics))

    def test_judge_rejects_truncation_without_retry(self):
        """不能把截断的模型输出补成成功，也不自动重复收费。"""
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
            )
        )
        client = JudgeClient("test-placeholder", transport=transport)
        with self.assertRaises(ValueError):
            client._request_content([], task="review")
        self.assertEqual(client.call_count, 1)

    def make_archive(self, root):
        """建立可校验的旧代码及已变化的当前代码，供历史复算边界测试。"""
        rel = "scripts/example.py"
        old = b"original code\n"
        digest = hashlib.sha256(old).hexdigest()
        frozen = root / "frozen"
        archived = frozen / "code" / rel
        archived.parent.mkdir(parents=True)
        archived.write_bytes(old)
        (frozen / "manifest.json").write_text(json.dumps({"files": {rel: digest}}))
        (root / "scripts").mkdir()
        (root / rel).write_text("refactored code")
        return rel, digest, frozen, archived

    def test_historical_recompute_resolves_exact_original_code(self):
        """当前源码改变时只能使用哈希相符的原代码资料核验旧成绩。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rel, digest, frozen, archived = self.make_archive(root)
            self.assertEqual(verified_historical_path(root, rel, digest, frozen), archived)

    def test_historical_recompute_cannot_fallback_for_changed_data(self):
        """原代码归档不能用来绕过知识库数据变化。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                verified_historical_path(root, "data/chunks.json", "old", root / "frozen")

    def test_tampered_archive_and_path_escape_are_rejected(self):
        """归档被修改或路径越界必须失败，不能静默当成原实验。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rel, digest, frozen, archived = self.make_archive(root)
            archived.write_text("tampered")
            with self.assertRaises(ValueError):
                verified_historical_path(root, rel, digest, frozen)
            with self.assertRaises(ValueError):
                verified_historical_path(root, "../escape.py", digest, frozen)
