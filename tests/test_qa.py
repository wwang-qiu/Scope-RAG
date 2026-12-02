"""模拟模型服务验证闭环控制流，不代替真实问答效果评测。"""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from scope_rag.generation.client import GlmClient, ModelAnswer
from scope_rag.pipelines.qa import answer_question


class QaTests(unittest.TestCase):
    # 功能：创建本轮可引用证据与模拟检索器。
    def setUp(self):
        self.searcher = SimpleNamespace(search=Mock(return_value={"hits": []}), chunks=[])
        self.filters = {"seller_type": "self_operated", "product_category": "automotive"}
        self.evidence = {
            "evidence": [
                {
                    "citation_id": "E1",
                    "chunk_id": "A",
                    "title": "政策",
                    "section": "第2条",
                    "source_url": "https://example.com/policy",
                    "text": "安装后不支持无理由退货",
                }
            ],
            "context": "[E1] 安装后不支持无理由退货",
        }

    # 功能：检查正常回答的引用映射，以及伪造引用不能被返回。
    def test_citations(self):
        client = Mock()
        client.answer.return_value = ModelAnswer(
            status="answered", answer="不支持无理由退货。[E1]", citations=["E1"]
        )
        with patch("scope_rag.pipelines.qa.assemble_evidence", return_value=self.evidence):
            result = answer_question("轮胎能退吗", self.filters, self.searcher, client, Path.cwd())
            self.assertEqual(result["sources"][0]["source_url"], "https://example.com/policy")
            for answer, citations in [("错误引用[E9]", ["E1"]), ("无引用", []), ("回答", ["E9"])]:
                client.answer.return_value = ModelAnswer(
                    status="answered", answer=answer, citations=citations
                )
                with self.assertRaises(ValueError):
                    answer_question("轮胎能退吗", self.filters, self.searcher, client, Path.cwd())

    # 功能：验证中文引用括号被统一，伪造的中文括号引用仍会被拒绝。
    def test_chinese_citation_brackets(self):
        client = Mock()
        client.answer.return_value = ModelAnswer(
            status="answered", answer="回答【E1】", citations=["E1"]
        )
        with patch("scope_rag.pipelines.qa.assemble_evidence", return_value=self.evidence):
            result = answer_question("问题", self.filters, self.searcher, client, Path.cwd())
            self.assertEqual(result["answer"], "回答[E1]")
            client.answer.return_value = ModelAnswer(
                status="answered", answer="回答【E9】", citations=["E1"]
            )
            with self.assertRaises(ValueError):
                answer_question("问题", self.filters, self.searcher, client, Path.cwd())

    # 功能：检查缺少范围及没有证据时，不调用生成服务。
    def test_missing_scope_and_no_evidence(self):
        client = Mock()
        result = answer_question("能退吗", {}, self.searcher, client, Path.cwd())
        self.assertEqual(result["status"], "needs_clarification")
        with patch("scope_rag.pipelines.qa.assemble_evidence", return_value={"evidence": []}):
            result = answer_question("能退吗", self.filters, self.searcher, client, Path.cwd())
            self.assertEqual(result["status"], "insufficient_evidence")
        client.answer.assert_not_called()

    # 功能：验证真实请求结构和JSON解析，拒绝非法或被截断的模型输出。
    def test_model_output(self):
        payload = {"status": "answered", "answer": "回答", "citations": ["E1"]}

        # 功能：检查模型请求中包含分隔的指令与问题证据。
        def respond(request):
            data = json.loads(request.content)
            self.assertEqual(data["model"], "glm-4-flash-250414")
            self.assertEqual(data["messages"][0]["role"], "system")
            instructions = data["messages"][0]["content"]
            self.assertIn("不要照抄整份商品清单", instructions)
            self.assertIn("限定必须保留", instructions)
            self.assertIn("不得声称已核实", instructions)
            self.assertIn("evidence", data["messages"][1]["content"])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
                    ]
                },
            )

        client = GlmClient("test-key", httpx.MockTransport(respond))
        self.assertEqual(client.answer("问题", "[E1]证据").citations, ["E1"])
        for content, reason in [("不是JSON", "stop"), (json.dumps(payload), "length")]:
            transport = httpx.MockTransport(
                lambda request, c=content, r=reason: httpx.Response(
                    200, json={"choices": [{"finish_reason": r, "message": {"content": c}}]}
                )
            )
            with self.assertRaises(ValueError):
                GlmClient("test-key", transport).answer("问题", "证据")


if __name__ == "__main__":
    unittest.main()
