"""检查存活/就绪分离、失败定位和错误脱敏，不访问收费模型。"""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from scope_rag.main import create_app


class ServiceStatusTests(unittest.TestCase):
    # 功能：存活检查不初始化模型；就绪失败保留503和具体依赖状态。
    def test_health_and_ready_are_separate(self):
        client = TestClient(create_app())
        with patch("scope_rag.api.health.inspect_dependencies") as inspect:
            response = client.get("/api/v1/health")
            self.assertEqual(response.status_code, 200)
            inspect.assert_not_called()
            inspect.return_value = {"ready": False, "dependencies": {"snapshot_integrity": False}}
            response = client.get("/api/v1/ready")
            self.assertEqual(response.status_code, 503)
            self.assertFalse(response.json()["ready"])

    # 功能：请求编号由服务生成，验证失败不回显原始问题字段。
    def test_validation_response_is_safe(self):
        client = TestClient(create_app())
        response = client.post("/api/v1/ask", json={"question": "private-example"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private-example", response.text)
        self.assertEqual(len(response.headers["X-Request-ID"]), 32)
        self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])

    # 功能：模型或快照初始化错误返回稳定错误码，不输出异常中的内部数据。
    def test_runtime_failure_is_classified(self):
        with patch("scope_rag.api.policy.get_runtime", side_effect=ValueError("secret-example")):
            response = TestClient(create_app()).post(
                "/api/v1/ask",
                json={
                    "question": "能退吗",
                    "seller_type": "self_operated",
                    "category": "automotive",
                },
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error_code"], "runtime_unavailable")
        self.assertNotIn("secret-example", response.text)

    # 功能：关闭未初始化运行时可安全重复执行。
    def test_close_is_idempotent(self):
        from scope_rag.api.policy import close_runtime

        with patch("scope_rag.api.policy._runtime", None):
            close_runtime()
            close_runtime()
