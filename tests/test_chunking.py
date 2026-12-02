"""切分的真实材料边界检查。"""

import json
import unittest
from pathlib import Path

from tokenizers import Tokenizer

from scope_rag.ingestion.chunking import build_chunks

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/processed/jd_automotive_aftersale/20261119T115302023933Z"
TOKENIZER = Path(r"C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx\tokenizer.json")


@unittest.skipUnless(FOLDER.exists() and TOKENIZER.exists(), "需要本地汽车政策和BGE分词器")
class ChunkingTests(unittest.TestCase):
    # 功能：读取本地样例并关闭截断，准备真实分词计数。
    def setUp(self):
        self.body = (FOLDER / "body.txt").read_bytes().decode("utf-8")
        self.metadata = json.loads((FOLDER / "parse.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self.count = lambda text: len(tokenizer.encode(text, add_special_tokens=True).ids)

    # 功能：检查原文位置、完整规则、token预算及图片排除。
    def test_complete_rules_and_traceability(self):
        result = build_chunks(self.body, self.metadata, self.count)
        self.assertEqual(len(result["chunks"]), 10)
        self.assertEqual(len(result["excluded"]), 1)
        self.assertEqual(len(result["chunks"][0]["required_context_ids"]), 8)
        for chunk in result["chunks"]:
            span = chunk["source_span"]
            self.assertEqual(chunk["text"], self.body[span["start"] : span["end"]])
            self.assertEqual(chunk["token_count"], self.count(chunk["retrieval_text"]))
            self.assertLessEqual(chunk["token_count"], 480)
            self.assertNotIn("[图片", chunk["retrieval_text"])
            self.assertIn("特殊规则以商品详情页介绍为准", chunk["retrieval_text"])
        automotive = next(c for c in result["chunks"] if c["key"] == "note_2")
        for word in ("轮胎", "安装后/使用后/商品一次性包装破损后", "不支持无理由退货"):
            self.assertIn(word, automotive["text"])

    # 功能：检查相同输入产生相同片段，且超长不会被静默截断。
    def test_repeatability_and_budget(self):
        result = build_chunks(self.body, self.metadata, self.count)
        self.assertEqual(result, build_chunks(self.body, self.metadata, self.count))
        with self.assertRaises(ValueError):
            build_chunks(self.body, self.metadata, self.count, budget=20)

    # 功能：检查规则缺失或商家范围变更时拒绝继续切分。
    def test_missing_rule_or_scope_rejected(self):
        with self.assertRaises(ValueError):
            build_chunks(self.body.replace("8.发货到店", "9.发货到店"), self.metadata, self.count)
        metadata = {**self.metadata, "seller_type": "third_party"}
        with self.assertRaises(ValueError):
            build_chunks(self.body, metadata, self.count)


if __name__ == "__main__":
    unittest.main()
