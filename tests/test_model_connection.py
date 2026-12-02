"""用模拟HTTP响应检查连接脚本，不调用真实模型、不需要真实密钥。"""

import json
import sys
import unittest
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_model import MODEL, check_connection  # noqa: E402


class ModelConnectionTests(unittest.TestCase):
    # 功能：检查请求模型、认证头以及正常回复解析。
    def test_success(self):
        # 功能：模拟服务器，验证请求后返回固定回复。
        def respond(request):
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            self.assertEqual(json.loads(request.content)["model"], MODEL)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "连接测试成功。"}, "finish_reason": "stop"}]
                },
            )

        result = check_connection("test-key", httpx.MockTransport(respond))
        self.assertEqual(result["reply"], "连接测试成功。")

    # 功能：验证可显式切换备用型号，且不允许意外调用未确认的收费型号。
    def test_explicit_backup_model(self):
        def respond(request):
            self.assertEqual(json.loads(request.content)["model"], "glm-4-flash-250414")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "连接测试成功。"}, "finish_reason": "stop"}]
                },
            )

        result = check_connection(
            "test-key", httpx.MockTransport(respond), model="glm-4-flash-250414"
        )
        self.assertEqual(result["model"], "glm-4-flash-250414")
        with self.assertRaises(ValueError):
            check_connection("test-key", model="glm-4.7-flashx")

    # 功能：检查认证失败、限流和非法响应不会误报成功或泄露响应中的密钥。
    def test_failures(self):
        for status, body in [(401, {"error": "test-key"}), (429, {}), (200, {})]:
            with self.subTest(status=status):
                transport = httpx.MockTransport(
                    lambda request, s=status, b=body: httpx.Response(s, json=b)
                )
                with self.assertRaises(ValueError) as caught:
                    check_connection("test-key", transport)
                self.assertNotIn("test-key", str(caught.exception))
        with self.assertRaises(ValueError):
            check_connection(" ")

    # 功能：区分模型繁忙和账号限流，不输出供应商原始错误正文。
    def test_business_error_codes(self):
        for code, expected in [("1305", "访问量过大"), ("1302", "速率限制")]:
            transport = httpx.MockTransport(
                lambda request, c=code: httpx.Response(
                    429, json={"error": {"code": c, "message": "test-key"}}
                )
            )
            with self.assertRaises(ValueError) as caught:
                check_connection("test-key", transport)
            self.assertIn(code, str(caught.exception))
            self.assertIn(expected, str(caught.exception))
            self.assertNotIn("test-key", str(caught.exception))

    # 功能：检查超时、空回答及被截断的输出被明确拒绝。
    def test_timeout_and_incomplete(self):
        # 功能：模拟请求超时。
        def timeout(request):
            raise httpx.ReadTimeout("timeout")

        with self.assertRaises(ValueError):
            check_connection("test-key", httpx.MockTransport(timeout))
        for content, reason in [("", "stop"), ("部分回复", "length")]:
            transport = httpx.MockTransport(
                lambda request, c=content, r=reason: httpx.Response(
                    200, json={"choices": [{"message": {"content": c}, "finish_reason": r}]}
                )
            )
            with self.assertRaises(ValueError):
                check_connection("test-key", transport)


if __name__ == "__main__":
    unittest.main()
