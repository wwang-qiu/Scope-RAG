"""实测问题的规则、负例、引用和共享修正预算回归。"""

import json
import unittest

import httpx
import test_deepseek as fixtures

from scope_rag.generation.answer_checks import answer_issues
from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.deepseek import AnswerSchemaError, DeepSeekClient
from scope_rag.pipelines.qa import answer_from_evidence
from scope_rag.pipelines.request_plan import plan_request
from scope_rag.retrieval.adaptive import rule_based_complexity


class MeasuredRepairs(unittest.TestCase):
    # 功能：验证物流口语和退款试算，并保留费用问题及否定范围的区别。
    def test_task_synonyms_and_negative(self):
        for q in ["DEMO-1002现在运输到什么地方", "查一下DEMO-1001包裹位置", "DEMO-1001包裹在哪里"]:
            self.assertIn("track_demo_order", plan_request(q).tool_tasks)
        for q in ["帮我算算DEMO-1001退回多少元", "DEMO-1002退费能拿到多少钱"]:
            self.assertIn("preview_demo_refund", plan_request(q).tool_tasks)
        self.assertNotIn("track_demo_order", plan_request("代检代修是否包含物流时间").tool_tasks)
        self.assertNotIn("track_demo_order", plan_request("退货物流费用规则是什么").tool_tasks)

    # 功能：新问候仍必须精确匹配，含政策的长句不能绕过检索。
    def test_social_whitelist_is_exact(self):
        for q in ["嗨", "感谢", "再见", "早上好", "辛苦了"]:
            self.assertEqual(rule_based_complexity(q).strategy, "direct")
        self.assertNotEqual(rule_based_complexity("早上好，轮胎安装能退吗").strategy, "direct")

    # 功能：没有来源支持的详情页模板不得因引用编号合法而通过。
    def test_unbacked_qualifier_and_supported_parent(self):
        e = {"citation_id": "E1", "text": "安装后不适用7天无理由退货。", "required_context_ids": []}
        a = ModelAnswer(
            status="answered",
            answer="安装后不适用7天无理由退货，具体以商品详情页展示为准。[E1]",
            citations=["E1"],
        )
        self.assertTrue(answer_issues(a, a.answer, [e], []))
        e["required_context_ids"] = ["P1"]
        self.assertFalse(
            answer_issues(
                a, a.answer, [e], [{"context_id": "P1", "text": "具体以商品详情页展示为准。"}]
            )
        )

    # 功能：同条包装说明中的安装排除不遗漏，但无此条款不能发明限制。
    def test_packaging_exclusion(self):
        e = {
            "citation_id": "E1",
            "text": "安装后非质量问题不支持退换货；独立包装需保留；遥控器需退回。",
            "required_context_ids": [],
        }
        a = ModelAnswer(status="answered", answer="遥控器需退回。[E1]", citations=["E1"])
        self.assertTrue(answer_issues(a, a.answer, [e], []))
        e["text"] = "独立包装需保留；遥控器需退回。"
        self.assertFalse(answer_issues(a, a.answer, [e], []))

    # 功能：缺失字段可在同一共享预算内修正，结构错误不得猜填默认答案。
    def test_schema_repair_uses_only_one_budget(self):
        fixture = fixtures.DeepSeekTests()
        fixture.setUp()
        responses = iter([fixture.response(json.dumps({"answer": "缺少字段"})), fixture.response()])
        client = DeepSeekClient(
            "test-only", transport=httpx.MockTransport(lambda req: next(responses))
        )
        result = answer_from_evidence("轮胎能退吗", fixture.pack, client, allow_candidates=True)
        self.assertEqual(result["generation_calls"], 2)
        self.assertEqual(result["revision_count"], 1)
        self.assertEqual(result["usage"]["total_tokens"], 260)

    # 功能：修正后仍缺字段直接失败，不进行第三次请求。
    def test_failed_schema_repair_stops(self):
        fixture = fixtures.DeepSeekTests()
        fixture.setUp()
        count = []

        def response(req):
            count.append(1)
            return fixture.response(json.dumps({"answer": "缺少字段"}))

        client = DeepSeekClient("test-only", transport=httpx.MockTransport(response))
        with self.assertRaises(AnswerSchemaError):
            answer_from_evidence("轮胎能退吗", fixture.pack, client, allow_candidates=True)
        self.assertEqual(len(count), 2)


if __name__ == "__main__":
    unittest.main()
