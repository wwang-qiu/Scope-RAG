"""验证已知生成失败分类与诊断信息不会回显原始响应、密钥或网络错误文本。"""

import json
import unittest

import httpx

from scope_rag.generation.deepseek import DeepSeekClient
from scope_rag.generation.errors import generation_error


class GenerationDiagnosticsTests(unittest.TestCase):
    # 功能：输出截断、JSON与输入预算失败都有稳定类型，不能全部归为未知生成失败。
    def test_known_failure_categories(self):
        cases = [
            ("DeepSeek JSON字段不符合答案Schema", "model_response_invalid"),
            ("DeepSeek content不是完整合法JSON", "model_response_invalid"),
            ("DeepSeek未正常完成：finish_reason=length", "model_output_incomplete"),
            ("完整问题、证据和系统提示超过输入字符护栏", "generation_input_budget_exceeded"),
        ]
        for message, expected in cases:
            self.assertEqual(generation_error(ValueError(message))[0], expected)

    # 功能：记录连接异常类型，禁止把错误原文或请求头中的密钥写入诊断。
    def test_transport_error_is_safe(self):
        def fail(request):
            raise httpx.ConnectError("sensitive-network-message", request=request)

        client = DeepSeekClient("sensitive-api-key", transport=httpx.MockTransport(fail))
        with self.assertRaisesRegex(ValueError, "网络连接失败"):
            client.answer("问题", '{"evidence":[]}')
        text = json.dumps(client.last_diagnostics)
        self.assertEqual(client.last_diagnostics["transport_error_type"], "ConnectError")
        self.assertNotIn("sensitive", text)

    # 功能：结构校验失败只保存错误类型和字符数，不保存模型原始输出。
    def test_schema_failure_metadata(self):
        def invalid(request):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"status":"answered","answer":"private-response"}'
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                },
            )

        client = DeepSeekClient("test-key", transport=httpx.MockTransport(invalid))
        with self.assertRaisesRegex(ValueError, "Schema"):
            client.answer("问题", '{"evidence":[]}')
        self.assertEqual(client.last_diagnostics["stage"], "answer_schema")
        self.assertIn("missing", client.last_diagnostics["schema_error_types"])
        self.assertNotIn("private-response", json.dumps(client.last_diagnostics))
        self.assertEqual(client.last_usage["total_tokens"], 12)
