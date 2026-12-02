"""本地真实BGE编码的关键检查。"""

import unittest
from pathlib import Path

import numpy as np

from scope_rag.retrieval.embedding import BgeEncoder

MODEL_DIR = Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx")


@unittest.skipUnless(MODEL_DIR.exists(), "需要已下载的本地BGE模型")
class EmbeddingTests(unittest.TestCase):
    # 功能：加载一次真实模型，供编码检查复用。
    @classmethod
    def setUpClass(cls):
        cls.encoder = BgeEncoder(MODEL_DIR)

    # 功能：验证向量维度、归一化和相同输入的一致性。
    def test_shape_and_normalization(self):
        vectors = self.encoder.encode(["轮胎安装后无理由退货", "轮胎安装后无理由退货"])
        self.assertEqual(vectors.shape, (2, 512))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-6)

    # 功能：验证查询前缀只按查询模式启用，且仍输出合法向量。
    def test_query_encoding(self):
        text = "轮胎安装后能无理由退货吗？"
        query = self.encoder.encode([text], is_query=True)
        explicit = self.encoder.encode([self.encoder.manifest["query_instruction"] + text])
        np.testing.assert_allclose(query, explicit, atol=1e-6)

    # 功能：验证空文本及超长输入不能静默生成向量。
    def test_invalid_input(self):
        for texts in ([], [" "], ["轮胎" * 600]):
            with self.assertRaises(ValueError):
                self.encoder.encode(texts)


if __name__ == "__main__":
    unittest.main()
