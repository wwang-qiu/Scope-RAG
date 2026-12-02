"""验证网页入口复用证据流程且不会绕过候选材料隔离。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from scope_rag.main import create_app


class PolicyApiTests(unittest.TestCase):
    # 功能：用替身验证参数透传和空证据阻断，不访问数据库或收费接口。
    def test_pending_not_enabled_by_default(self):
        search = SimpleNamespace(search=lambda *args: {"status": "no_eligible_evidence"})
        encoder = SimpleNamespace(tokenizer=None)
        runtime = (None, SimpleNamespace(bundle=None), encoder, search)
        with (
            patch("scope_rag.api.policy.get_runtime", return_value=runtime),
            patch(
                "scope_rag.generation.evidence_v2.assemble_policy_evidence",
                return_value={"status": "insufficient_evidence", "evidence": []},
            ) as assemble,
        ):
            response = TestClient(create_app()).post(
                "/api/v1/ask",
                json={
                    "question": "能退吗",
                    "seller_type": "self_operated",
                    "category": "automotive",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "insufficient_evidence")
        self.assertFalse(assemble.call_args.kwargs["allow_candidates"])

    # 功能：拒绝空白问题，避免无效请求触发模型调用。
    def test_blank_question(self):
        response = TestClient(create_app()).post(
            "/api/v1/ask",
            json={"question": "  ", "seller_type": "self_operated", "category": "automotive"},
        )
        self.assertEqual(response.status_code, 422)
