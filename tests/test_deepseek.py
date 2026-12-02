"""DeepSeek请求协议、异常脱敏与V2问答引用验证；全部使用模拟API。"""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

import httpx

from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.deepseek import DeepSeekClient
from scope_rag.generation.evidence_v2 import render_context
from scope_rag.pipelines.qa_v2 import answer_from_evidence


class DeepSeekTests(unittest.TestCase):
    # 功能：准备一条未准入但来源明确的开发证据，不依赖数据库和网络。
    def setUp(self):
        self.evidence = {
            "citation_id": "E1",
            "chunk_id": "a",
            "title": "政策",
            "section": "限制",
            "scope": {"seller_type": "self_operated", "product_category": "automotive"},
            "text": "轮胎安装后不支持无理由退货，具体以详情页标注为准。",
            "source_url": "https://help.jd.com/test",
            "required_context_ids": [],
            "review_status": "pending",
            "index_admission_approved": False,
            "source_information_gaps": [],
            "conflict_ids": [],
        }
        self.pack = {
            "status": "evidence_candidates",
            "evidence": [self.evidence],
            "parents": [],
            "context": render_context([self.evidence], []),
            "collection": "candidate",
        }
        self.answer = {
            "status": "answered",
            "answer": "按所提供的政策，不支持无理由退货，具体以详情页标注为准。[E1]",
            "citations": ["E1"],
        }

    # 功能：创建模拟成功API响应，可替换内容及结束原因验证失败路径。
    def response(self, content=None, finish="stop"):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": finish,
                        "message": {
                            "content": json.dumps(self.answer, ensure_ascii=False)
                            if content is None
                            else content
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            },
        )

    # 功能：完整串联请求、结构化输出和来源映射，同时核对官方地址、JSON模式及预算。
    def test_full_pipeline_and_request(self):
        def respond(request):
            self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-only-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(body["thinking"], {"type": "disabled"})
            self.assertFalse(body["stream"])
            self.assertEqual(body["messages"][0]["role"], "system")
            data = json.loads(body["messages"][1]["content"])
            self.assertEqual(data["evidence"]["evidence"][0]["citation_id"], "E1")
            return self.response()

        client = DeepSeekClient("test-only-key", transport=httpx.MockTransport(respond))
        result = answer_from_evidence("轮胎安装后能退吗", self.pack, client, allow_candidates=True)
        self.assertEqual(result["sources"][0]["chunk_id"], "a")
        self.assertTrue(result["development_only"])
        self.assertEqual(result["usage"]["total_tokens"], 130)
        self.assertEqual(result["checks"]["claim_support"], "not_automatically_verified")

    # 功能：空白、畸形JSON及截断输出不能被当作成功答案。
    def test_invalid_model_responses(self):
        for content, finish in [
            (" ", "stop"),
            ("invalid-json", "stop"),
            ('{"status":"answered"}', "stop"),
            ("{}", "length"),
        ]:
            client = DeepSeekClient(
                "test-only-key",
                transport=httpx.MockTransport(
                    lambda request, c=content, f=finish: self.response(c, f)
                ),
            )
            with self.assertRaises(ValueError):
                client.answer("问题", self.pack["context"])

    # 功能：完整JSON围栏可兼容，但解释前缀、局部JSON和错误Schema仍被阻断。
    def test_fenced_json_and_specific_diagnostics(self):
        content = json.dumps(self.answer, ensure_ascii=False)
        for wrapped in ["```json\n" + content + "\n```", "```\n" + content + "\n```"]:
            client = DeepSeekClient(
                "test-only-key",
                transport=httpx.MockTransport(lambda request, text=wrapped: self.response(text)),
            )
            self.assertEqual(client.answer("问题", self.pack["context"]).status, "answered")
        for text, finish, expected in [
            (" ", "stop", "空白content"),
            ("prefix " + content, "stop", "不是完整合法JSON"),
            (
                json.dumps({**self.answer, "status": "test-only-key"}),
                "stop",
                "status:literal_error",
            ),
            (json.dumps({**self.answer, "citations": "E1"}), "stop", "citations:list_type"),
            (content, "length", "finish_reason=length"),
        ]:
            client = DeepSeekClient(
                "test-only-key",
                transport=httpx.MockTransport(
                    lambda request, c=text, f=finish: self.response(c, f)
                ),
            )
            with self.assertRaisesRegex(ValueError, expected) as caught:
                client.answer("问题", self.pack["context"])
            self.assertNotIn("test-only-key", str(caught.exception))

    # 功能：HTTP与网络错误只返回安全说明，不回显凭证或服务器原始错误正文。
    def test_http_errors_and_timeout(self):
        for code in [401, 402, 429, 503]:
            client = DeepSeekClient(
                "test-only-key",
                transport=httpx.MockTransport(
                    lambda request, c=code: httpx.Response(c, text="test-only-key")
                ),
            )
            with self.assertRaises(ValueError) as error:
                client.answer("问题", self.pack["context"])
            self.assertIn(str(code), str(error.exception))
            self.assertNotIn("test-only-key", str(error.exception))

        def timeout(request):
            raise httpx.ReadTimeout("test-only-key")

        client = DeepSeekClient("test-only-key", transport=httpx.MockTransport(timeout))
        with self.assertRaisesRegex(ValueError, "超时"):
            client.answer("问题", self.pack["context"])

    # 功能：空证据不调用API，默认拒绝未准入数据，证据包和依赖被修改时阻断。
    def test_generation_guards(self):
        client = Mock()
        result = answer_from_evidence(
            "问题", {"status": "insufficient_evidence", "evidence": []}, client
        )
        self.assertEqual(result["status"], "insufficient_evidence")
        client.answer.assert_not_called()
        with self.assertRaises(ValueError):
            answer_from_evidence("问题", self.pack, client)
        pack = deepcopy(self.pack)
        pack["context"] += "extra"
        with self.assertRaises(ValueError):
            answer_from_evidence("问题", pack, client, allow_candidates=True)
        self.evidence["required_context_ids"] = ["P9"]
        self.pack["context"] = render_context([self.evidence], [])
        with self.assertRaises(ValueError):
            answer_from_evidence("问题", self.pack, client, allow_candidates=True)

    # 功能：拒绝伪造、未声明、未在正文使用和父编号引用，支持中文引用括号。
    def test_citation_consistency(self):
        client = Mock(model="deepseek-flash", last_usage={})
        for text, citations in [
            ("回答[E9]", ["E9"]),
            ("回答[E1]", []),
            ("回答", ["E1"]),
            ("回答[P1]", ["P1"]),
        ]:
            client.answer.return_value = ModelAnswer(
                status="answered", answer=text, citations=citations
            )
            with self.assertRaises(ValueError):
                answer_from_evidence("问题", self.pack, client, allow_candidates=True)
        client.answer.return_value = ModelAnswer(
            status="answered", answer="回答，具体以商品详情页标注为准。【E1】", citations=["E1"]
        )
        result = answer_from_evidence("问题", self.pack, client, allow_candidates=True)
        self.assertEqual(result["answer"], "回答，具体以商品详情页标注为准。[E1]")

    # 功能：引用合法的额外断言也不能被标成已完成语义验证，留给质量核对发现。
    def test_valid_ids_do_not_prove_claim_support(self):
        client = Mock(model="deepseek-flash", last_usage={})
        client.answer.return_value = ModelAnswer(
            status="answered",
            answer="质量问题保证退款，具体以商品详情页标注为准。[E1]",
            citations=["E1"],
        )
        result = answer_from_evidence("问题", self.pack, client, allow_candidates=True)
        self.assertEqual(result["checks"]["claim_support"], "not_automatically_verified")
        self.assertEqual(result["checks"]["scope_and_condition_faithfulness"], "requires_review")
