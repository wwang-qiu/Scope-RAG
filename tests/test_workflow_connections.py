"""组合路径回归：统一指代、完整任务、部分失败、业务事实及压缩证据衔接。"""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scope_rag.context import compress_reference_context
from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.evidence import render_context
from scope_rag.pipelines.adaptive_qa import AdaptivePolicyQA
from scope_rag.pipelines.graph_qa import GraphPolicyQA
from scope_rag.pipelines.qa import answer_from_evidence
from scope_rag.pipelines.request_plan import plan_request, validated_order_facts
from scope_rag.tools.registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[1]


# 功能：模拟原生工具规划输出，实际执行仍走正式注册表和StateGraph。
def message(name="track_demo_order", oid="DEMO-1001"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps({"order_id": oid})},
            }
        ],
    }


# 功能：构造不访问外部模型的受控客户端，避免测试产生费用。
def client():
    return SimpleNamespace(call_count=0, usage_events=[])


# 功能：构造可观察的政策子任务返回值，以检查是否真正执行和接收事实。
def policy():
    item = Mock()
    item.run.return_value = {
        "status": "answered",
        "answer": "按政策可核查。[E1]",
        "sources": [],
        "llm_calls": 0,
    }
    return item


class RequestPlanTests(unittest.TestCase):
    # 功能：完整混合问法及常见改写都保留工具和政策两个任务。
    def test_mixed_variants(self):
        for text in (
            "查DEMO-1001的物流，并判断是否支持退换货",
            "DEMO-1001到哪了，还能不能退？",
            "查订单DEMO-1001物流，顺便看看能否退货",
            "查DEMO-1001物流，可以换货吗",
        ):
            plan = plan_request(text)
            self.assertTrue(plan.needs_policy)
            self.assertIn("track_demo_order", plan.tool_tasks)

    # 功能：只继承同范围历史里最近明确订单，多个订单或换对象时必须追问。
    def test_order_resolution_boundaries(self):
        plan = plan_request("那物流到哪了？", ["查DEMO-1001的物流"])
        self.assertEqual(plan.order_ids, ["DEMO-1001"])
        self.assertTrue(plan.memory_used)
        self.assertTrue(plan_request("那物流呢", ["查DEMO-1001和DEMO-1002"]).clarification)
        self.assertTrue(plan_request("另一个订单物流呢", ["查DEMO-1001"]).clarification)
        self.assertEqual(
            plan_request("查DEMO-1002的物流", ["查DEMO-1001"]).order_ids, ["DEMO-1002"]
        )

    # 功能：一般物流政策和周期问题仍进入RAG，不被误当成个人物流查询。
    def test_general_policy_keeps_rag(self):
        for question in (
            "退货物流费用由谁承担？",
            "代检代修多久，物流时间算吗？",
            "第三方商家的物流规则是什么？",
        ):
            plan = plan_request(question)
            self.assertTrue(plan.needs_policy)
            self.assertEqual(plan.tool_tasks, [])
            self.assertFalse(plan.clarification)


class ConnectedGraphTests(unittest.TestCase):
    # 功能：构造两轮后停止的实际图，保留规划和政策函数调用记录。
    def graph(self, pol=None, messages=None):
        pol = pol or policy()
        planner = Mock(side_effect=messages or [message(), {"tool_calls": []}])
        return GraphPolicyQA(ROOT, pol, client, planner=planner), pol, planner

    # 功能：工具追问确实继续工具路径，不把补全订单后的问题送去搜政策。
    def test_tool_followup_connected(self):
        graph, pol, planner = self.graph()
        result = graph.run(
            "那物流到哪了？", "self_operated", "automotive", history=["查DEMO-1001的物流"]
        )
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["memory_used"])
        self.assertIn("DEMO-1001", result["effective_question"])
        self.assertEqual(planner.call_count, 2)
        pol.run.assert_not_called()

    # 功能：混合问题执行物流、核验订单和政策三部分，并传入真实模拟安装状态。
    def test_mixed_tasks_and_facts(self):
        graph, pol, _ = self.graph()
        result = graph.run("查DEMO-1001的物流，并判断是否支持退换货", "self_operated", "automotive")
        self.assertEqual(result["completion_status"], "complete")
        pol.run.assert_called_once()
        facts = pol.run.call_args.kwargs["case_facts"]
        self.assertTrue(facts[0]["installed"])
        self.assertEqual(facts[0]["product"], "模拟汽车轮胎")
        self.assertTrue(all(t["status"] == "completed" for t in result["task_results"]))
        self.assertNotIn("物流", pol.run.call_args.args[0])
        self.assertIn("DEMO-1001", pol.run.call_args.args[0])

    # 功能：工具失败不能被政策成功覆盖，明确保留未完成物流子任务。
    def test_tool_failure_not_hidden(self):
        graph, pol, _ = self.graph()
        original = graph.registry.call
        graph.backend = Mock()
        graph.backend.call.side_effect = lambda name, args: (
            (_ for _ in ()).throw(RuntimeError("offline"))
            if name == "track_demo_order"
            else original(name, args)
        )
        result = graph.run("查DEMO-1001的物流并说明退货政策", "self_operated", "automotive")
        pol.run.assert_called_once()
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["completion_status"], "partial")
        self.assertIn("尚未完成", result["answer"])

    # 功能：模型漏选物流时任务验收会发现，不因读了订单就认为混合任务完成。
    def test_model_omission_is_partial(self):
        graph, _, _ = self.graph(messages=[message("get_demo_order"), {"tool_calls": []}])
        result = graph.run("查DEMO-1001的物流并说明退货政策", "self_operated", "automotive")
        self.assertEqual(result["completion_status"], "partial")
        self.assertTrue(
            any(
                t["task"] == "track_demo_order" and t["status"] == "not_completed"
                for t in result["task_results"]
            )
        )

    # 功能：重复规划复用先前成功结果，不重复执行，也不让去重记录造成假失败。
    def test_duplicate_result_reused(self):
        graph, _, _ = self.graph(messages=[message(), message()])
        graph.backend = Mock(wraps=graph.registry)
        result = graph.run("查DEMO-1001物流", "self_operated", "automotive")
        self.assertEqual(graph.backend.call.call_count, 1)
        self.assertEqual(result["completion_status"], "complete")

    # 功能：未知或跨范围订单没有可用于政策判断的业务事实，禁止装作全部成功。
    def test_unknown_and_scope(self):
        for oid, category in (("DEMO-9999", "automotive"), ("DEMO-1001", "computer")):
            graph, pol, _ = self.graph(messages=[message(oid=oid), {"tool_calls": []}])
            result = graph.run(f"查{oid}物流并说明退货政策", "self_operated", category)
            self.assertNotEqual(result["status"], "answered")
            self.assertEqual(result["case_facts"], [])
            self.assertFalse(pol.run.call_args.kwargs["case_facts_complete"])

    # 功能：政策异常时保留已经取得的物流结果，整体仍为部分完成。
    def test_policy_failure_keeps_tools(self):
        pol = policy()
        pol.run.side_effect = ValueError("generation failed")
        graph, _, _ = self.graph(pol)
        result = graph.run("查DEMO-1001物流并说明退货政策", "self_operated", "automotive")
        self.assertEqual(result["completion_status"], "partial")
        self.assertTrue(result["tool_records"])
        self.assertEqual(result["status"], "insufficient_evidence")

    # 功能：纯政策追问保留下层已消歧问题，后续记忆不会退化成只有代词的原话。
    def test_policy_resolved_question_preserved(self):
        pol = policy()
        pol.run.return_value["effective_question"] = "京东自营轮胎质量问题还能退吗"
        graph, _, _ = self.graph(pol)
        result = graph.run(
            "那质量问题呢", "self_operated", "automotive", history=["京东自营轮胎安装后能退吗"]
        )
        self.assertEqual(result["effective_question"], "京东自营轮胎质量问题还能退吗")


class EvidenceConnectionTests(unittest.TestCase):
    # 功能：构造规范证据，核验压缩、业务事实和生成之间的传递关系。
    def package(self):
        evidence = [
            {
                "citation_id": f"E{i}",
                "chunk_id": str(i),
                "title": "政策标题" * 20,
                "section": "条款",
                "scope": {"seller_type": "self_operated", "product_category": "automotive"},
                "text": "安装后不支持无理由退货。",
                "source_url": "https://help.jd.com/test",
                "required_context_ids": [],
                "review_status": "reviewed",
                "index_admission_approved": True,
                "conflict_ids": [],
            }
            for i in range(1, 4)
        ]
        return {
            "status": "evidence_candidates",
            "evidence": evidence,
            "parents": [],
            "context": render_context(evidence, []),
        }

    # 功能：压缩后的证据可进入生成；改动政策原文仍会被映射校验拒绝。
    def test_compressed_generation_boundary(self):
        package = self.package()
        package["context"] = compress_reference_context(package["context"], 100)
        model = Mock()
        model.last_usage = {}
        model.model = "test"
        model.answer.return_value = ModelAnswer(
            status="answered", answer="安装后不支持无理由退货。[E1]", citations=["E1"]
        )
        result = answer_from_evidence("安装后能退吗", package, model)
        self.assertEqual(result["status"], "answered")
        payload = json.loads(package["context"])
        payload["evidence"][0]["text"] = "篡改政策"
        package["context"] = json.dumps(payload, ensure_ascii=False)
        with self.assertRaises(ValueError):
            answer_from_evidence("能退吗", package, model)

    # 功能：订单事实单独进入生成上下文，不新增或伪造E引用，事实篡改会被拒绝。
    def test_order_facts_separate_from_policy(self):
        package = self.package()
        order = ToolRegistry().call("get_demo_order", {"order_id": "DEMO-1001"})["order"]
        package["case_facts"] = [validated_order_facts(order, "self_operated", "automotive")]
        payload = json.loads(package["context"])
        payload["case_facts"] = package["case_facts"]
        package["context"] = json.dumps(payload, ensure_ascii=False)
        model = Mock()
        model.last_usage = {}
        model.model = "test"
        model.answer.return_value = ModelAnswer(
            status="answered", answer="安装后不支持无理由退货。[E1]", citations=["E1"]
        )
        result = answer_from_evidence("能退吗", package, model)
        self.assertEqual(len(result["sources"]), 1)
        self.assertTrue(json.loads(model.answer.call_args.args[1])["case_facts"][0]["installed"])
        payload["case_facts"] = deepcopy(payload["case_facts"])
        payload["case_facts"][0]["installed"] = False
        package["context"] = json.dumps(payload, ensure_ascii=False)
        with self.assertRaises(ValueError):
            answer_from_evidence("能退吗", package, model)

    # 功能：业务事实同时进入召回、证据包和生成，并提前保留输入预算。
    def test_full_policy_fact_handoff(self):
        package = self.package()
        package["budget"] = {}
        order = ToolRegistry().call("get_demo_order", {"order_id": "DEMO-1001"})["order"]
        facts = [validated_order_facts(order, "self_operated", "automotive")]
        search = Mock()
        search.search.return_value = {"hits": []}
        encoder = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1]))
        )

        # 功能：注入当前测试的编码器与检索器，不加载本机数据库。
        def runtime():
            return ROOT, SimpleNamespace(bundle=None), encoder, search

        qa = AdaptivePolicyQA(runtime, client)
        with (
            patch("scope_rag.pipelines.adaptive_qa.assemble_policy_evidence", return_value=package),
            patch(
                "scope_rag.pipelines.adaptive_qa.answer_from_evidence",
                return_value={"status": "answered"},
            ) as answer,
        ):
            qa.run("这单能退吗", "self_operated", "automotive", case_facts=facts)
            self.assertIn("已安装", search.search.call_args.args[0])
            self.assertTrue(answer.call_args.args[1]["case_facts"])
