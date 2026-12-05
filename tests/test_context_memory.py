"""压缩、长期记忆、工具、真实LangGraph与MCP协议的回归验证。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx

from scope_rag.context import (
    ContextManager,
    compress_reference_context,
    expand_reference_context,
)
from scope_rag.evaluation import summarize_quality
from scope_rag.generation.deepseek import DeepSeekClient
from scope_rag.generation.tool_calls import request_tool_calls
from scope_rag.long_memory import LongTermMemory
from scope_rag.pipelines.graph_qa import GraphPolicyQA
from scope_rag.skills import load_skills
from scope_rag.tools.mcp_client import McpToolBackend
from scope_rag.tools.registry import ToolRegistry


class ContextAndMemoryTests(unittest.TestCase):
    # 功能：压缩结果只包含原话、预算内且保留相关旧话与近期内容。
    def test_extractive_budget_and_stages(self):
        history = ["轮胎安装后的退货问题", *[f"电脑{i}的问题" * 10 for i in range(15)], "那质量呢"]
        kept, report = ContextManager(300).prepare("轮胎安装", history)
        self.assertTrue(set(kept) <= set(history))
        self.assertLessEqual(report["after_chars"], 300)
        self.assertIn("extractive_summary", report["stages"])
        self.assertIn(history[0], kept)

    # 功能：跨实例读取持久记忆，范围改变、主动删除和TTL均能清除旧数据。
    def test_persistence_scope_delete_and_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, sid, now = Path(tmp) / "memory.db", str(uuid4()), [100.0]
            scope = ("self_operated", "automotive", False)
            store = LongTermMemory(path, clock=lambda: now[0])
            store.remember(sid, scope, "轮胎安装后能退吗")
            reopened = LongTermMemory(path, clock=lambda: now[0])
            self.assertTrue(reopened.recall(sid, scope, "那质量问题呢")[0])
            self.assertFalse(reopened.recall(sid, ("third_party", "automotive", False), "轮胎")[0])
            store.remember(sid, scope, "轮胎")
            store.forget(sid)
            self.assertFalse(store.recall(sid, scope, "轮胎")[0])
            store.remember(sid, scope, "轮胎")
            now[0] += 31 * 86400
            self.assertFalse(store.recall(sid, scope, "轮胎")[0])

    # 功能：参数化SQL保留恶意输入原文但不执行它，非法UUID被拒绝。
    def test_memory_is_data_and_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LongTermMemory(Path(tmp) / "memory.db", max_turns=2)
            sid, scope = str(uuid4()), ("self_operated", "computer", False)
            for turn in ("old", "DROP TABLE sessions;", "new"):
                store.remember(sid, scope, turn)
            result, _ = store.recall(sid, scope, "new")
            self.assertNotIn("old", result)
            self.assertIn("DROP TABLE sessions;", result)
            with self.assertRaises(ValueError):
                store.remember("bad", scope, "question")

    # 功能：证据压缩可完整还原政策文字、否定条件和元数据，不以删条件换长度。
    def test_reference_compression_is_reversible(self):
        payload = {
            "evidence": [
                {
                    "citation_id": f"E{i}",
                    "title": "同一政策标题" * 10,
                    "section": "条件",
                    "scope": {"seller_type": "self_operated"},
                    "text": "安装后不支持无理由退货；具体以详情页为准",
                    "required_context_ids": [],
                }
                for i in range(1, 6)
            ],
            "required_parent_contexts": [],
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        compressed = compress_reference_context(raw, 100)
        self.assertEqual(expand_reference_context(compressed), payload)
        self.assertLess(len(compressed), len(raw))

    # 功能：未评审或全未知不能报告零幻觉；已判声明的分母明确。
    def test_quality_denominators(self):
        self.assertIsNone(
            summarize_quality([{"http_status": 200}])["unsupported_claim_rate_on_judged_claims"]
        )
        result = summarize_quality(
            [
                {
                    "http_status": 200,
                    "review": {
                        "correct": False,
                        "claims": [
                            {"label": "supported"},
                            {"label": "unsupported"},
                            {"label": "unknown"},
                        ],
                    },
                }
            ]
        )
        self.assertEqual(result["unsupported_claim_rate_on_judged_claims"], 0.5)
        self.assertEqual(result["unknown_claims"], 1)


class ToolWorkflowTests(unittest.TestCase):
    # 功能：构造原生Function Calling格式，测试图的真实工具规划与执行分支。
    def tool_message(self, name="track_demo_order", arguments=None):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments or {"order_id": "DEMO-1001"}),
                    },
                }
            ],
        }

    # 功能：工具金额使用整数分，未知订单、非法参数和真实订单号不可绕过校验。
    def test_registry(self):
        tools = ToolRegistry()
        value = tools.call("preview_demo_refund", {"order_id": "DEMO-1001", "fee_cents": 100})
        self.assertEqual(value["preview_cents"], 89800)
        self.assertFalse(value["submitted"])
        self.assertEqual(
            tools.call("get_demo_order", {"order_id": "DEMO-9999"})["status"], "not_found"
        )
        for name, args in (
            ("refund_real", {}),
            ("get_demo_order", {"order_id": "real123"}),
            ("preview_demo_refund", {"order_id": "DEMO-1001", "fee_cents": True}),
        ):
            with self.assertRaises(ValueError):
                tools.call(name, args)

    # 功能：Skill文件修改后立即重新加载，未知工具导致拒绝加载。
    def test_skills_hot_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skill.json"
            value = {"name": "tracking", "description": "物流", "tools": ["track_demo_order"]}
            path.write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(load_skills(Path(tmp))[0].name, "tracking")
            value["tools"] = ["unknown"]
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_skills(Path(tmp))

    # 功能：真实StateGraph执行工具循环，并确保纯工具查询不加载政策模型。
    def test_graph_tool_loop(self):
        root = Path(__file__).resolve().parents[1]
        policy = Mock()
        planner = Mock(side_effect=[self.tool_message(), {"tool_calls": [], "role": "assistant"}])
        graph = GraphPolicyQA(root, policy, lambda: SimpleNamespace(call_count=0), planner=planner)
        result = graph.run("查订单DEMO-1001的物流", "self_operated", "automotive")
        self.assertEqual(result["workflow_engine"], "langgraph")
        self.assertIn("execute_tools", result["workflow_trace"])
        self.assertEqual(result["tool_records"][0]["result"]["status"], "ok")
        self.assertEqual(result["tool_planning_rounds"], 2)
        policy.run.assert_not_called()

    # 功能：政策分支复用原链路，缺模拟订单号时追问，均不调用工具规划。
    def test_graph_policy_and_clarify(self):
        root, planner, policy = Path(__file__).resolve().parents[1], Mock(), Mock()
        policy.run.return_value = {"status": "answered", "answer": "政策", "sources": []}
        graph = GraphPolicyQA(root, policy, Mock(), planner=planner)
        self.assertEqual(graph.run("轮胎能退吗", "self_operated", "automotive")["answer"], "政策")
        self.assertEqual(
            graph.run("查订单物流", "self_operated", "automotive")["status"], "needs_clarification"
        )
        planner.assert_not_called()

    # 功能：工具只访问用户明确给出的模拟订单，跨品类不读取业务结果。
    def test_tool_scope_and_unprovided_id(self):
        root = Path(__file__).resolve().parents[1]
        planner = Mock(side_effect=[self.tool_message(), {"tool_calls": []}])
        graph = GraphPolicyQA(
            root, Mock(), lambda: SimpleNamespace(call_count=0, usage_events=[]), planner=planner
        )
        value = graph.run("订单DEMO-1001物流", "self_operated", "computer")
        self.assertEqual(value["status"], "needs_clarification")
        planner = Mock(return_value=self.tool_message(arguments={"order_id": "DEMO-1002"}))
        graph = GraphPolicyQA(
            root, Mock(), lambda: SimpleNamespace(call_count=0, usage_events=[]), planner=planner
        )
        with self.assertRaises(ValueError):
            graph.run("订单DEMO-1001物流", "self_operated", "automotive")

    # 功能：原生tools请求通过注入传输验证，未知函数和截断响应被拒绝。
    def test_native_function_call_protocol(self):
        message = self.tool_message()

        def handle(request):
            payload = json.loads(request.content)
            self.assertIn("tools", payload)
            self.assertNotIn("response_format", payload)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": message, "finish_reason": "tool_calls"}],
                    "usage": {"total_tokens": 10},
                },
            )

        client = DeepSeekClient("test", transport=httpx.MockTransport(handle))
        result = request_tool_calls(
            client, [{"role": "user", "content": "物流"}], ToolRegistry().definitions()
        )
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "track_demo_order")
        self.assertEqual(client.call_count, 1)
        message["tool_calls"][0]["function"]["name"] = "unknown"
        with self.assertRaises(ValueError):
            request_tool_calls(client, [], ToolRegistry().definitions())

    # 功能：真实启动MCP子进程完成initialize、list_tools和call_tool，非模拟传输。
    def test_real_mcp_transport(self):
        result = McpToolBackend(timeout=30).call("track_demo_order", {"order_id": "DEMO-1001"})
        self.assertTrue(result["demo_only"])
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["events"])


class FailureAndApiTests(unittest.TestCase):
    # 功能：工具规划失败返回明确不完整状态，不伪造订单结果或悄悄重试。
    def test_planner_failure_fallback(self):
        graph = GraphPolicyQA(
            Path(__file__).resolve().parents[1],
            Mock(),
            lambda: SimpleNamespace(call_count=0, usage_events=[]),
            planner=Mock(side_effect=ValueError("invalid JSON")),
        )
        result = graph.run("查订单DEMO-1001", "self_operated", "automotive")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("tool_planning_failed", result["workflow_trace"])

    # 功能：真实HTTP API默认使用图，模拟订单缺失时追问，Skill目录可发现。
    def test_graph_api_and_skills(self):
        from fastapi.testclient import TestClient

        from scope_rag.main import create_app

        with TestClient(create_app()) as client:
            result = client.post(
                "/api/v1/ask",
                json={
                    "question": "查订单物流",
                    "seller_type": "self_operated",
                    "category": "automotive",
                },
            )
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["workflow_engine"], "langgraph")
            self.assertEqual(result.json()["status"], "needs_clarification")
            self.assertEqual(len(client.get("/api/v1/skills").json()["skills"]), 3)

    # 功能：拒绝未加密的远程MCP和包含明文凭证的URL。
    def test_mcp_url_boundary(self):
        for url in ("http://example.com/mcp", "https://user:password@example.com/mcp"):
            with self.assertRaises(ValueError):
                McpToolBackend(url=url)


class PersistentApiTests(unittest.TestCase):
    # 功能：用户开启才保存，重新创建短期会话后可召回，删除接口同步清除长期数据。
    def test_opt_in_reopen_and_delete(self):
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from scope_rag.api import policy
        from scope_rag.main import create_app
        from scope_rag.memory import SessionStore

        with tempfile.TemporaryDirectory() as tmp:
            store = LongTermMemory(Path(tmp) / "memory.db")
            payload = {
                "question": "轮胎安装后能退吗",
                "seller_type": "self_operated",
                "category": "automotive",
                "long_term_memory": True,
            }
            fake = {
                "status": "answered",
                "answer": "测试替身",
                "sources": [],
                "strategy": "single",
                "effective_question": payload["question"],
            }
            with (
                patch.object(policy, "get_long_memory", return_value=store),
                patch("scope_rag.pipelines.graph_qa.GraphPolicyQA.run", return_value=fake),
            ):
                with TestClient(create_app()) as client:
                    first = client.post("/api/v1/ask", json=payload).json()
                    sid = first["session_id"]
                    policy._sessions = SessionStore()
                    second = client.post(
                        "/api/v1/ask", json={**payload, "session_id": sid, "question": "那质量呢"}
                    ).json()
                    self.assertTrue(second["long_term_memory"]["matched"])
                    self.assertEqual(client.delete("/api/v1/sessions/" + sid).status_code, 200)
                    self.assertFalse(
                        store.recall(sid, ("self_operated", "automotive", False), "轮胎")[0]
                    )
