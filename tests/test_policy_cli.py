"""确保CLI问答复用API、会话与检索预算，不另建绕过校验的模型入口。"""

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

SPEC = importlib.util.spec_from_file_location(
    "milvus_policy", Path(__file__).resolve().parents[1] / "scripts/milvus_policy.py"
)
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class PolicyCliTests(unittest.TestCase):
    # 功能：检查同一问答接口接收策略、会话与范围，客户端不传API密钥。
    def test_strategy_scope_and_session_forwarded(self):
        def respond(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:8002/api/v1/ask")
            self.assertNotIn("authorization", request.headers)
            data = json.loads(request.content)
            self.assertEqual(data["strategy"], "multi")
            self.assertEqual(data["session_id"], "session-example")
            self.assertFalse(data["allow_candidates"])
            self.assertEqual(data["max_retrieval_rounds"], 2)
            return httpx.Response(200, json={"status": "answered", "answer": "测试", "sources": []})

        args = SimpleNamespace(
            question="问题",
            seller_type="self_operated",
            category="computer",
            allow_candidates=False,
            strategy="multi",
            max_retrieval_rounds=2,
            session_id="session-example",
        )
        result = cli.ask_api(args, httpx.MockTransport(respond))
        self.assertEqual(result["status"], "answered")

    # 功能：后端失败不能被当作正常答案返回。
    def test_api_failure_is_not_answer(self):
        args = SimpleNamespace(
            question="问题",
            seller_type="self_operated",
            category="computer",
            allow_candidates=False,
            strategy="single",
            max_retrieval_rounds=3,
            session_id=None,
        )
        with self.assertRaises(ValueError):
            cli.ask_api(args, httpx.MockTransport(lambda request: httpx.Response(503)))
