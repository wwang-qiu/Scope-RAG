"""回放政策过度解读与拒答滥引，保证直接有据事实仍可保留引用。"""

import unittest

from scope_rag.generation.answer_checks import answer_issues
from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.evidence import render_context
from scope_rag.pipelines.qa import answer_from_evidence


def check(text, source, status="answered"):
    answer = ModelAnswer(status=status, answer=text, citations=["E1"])
    return answer_issues(answer, text, [{"citation_id": "E1", "text": source}], [])


class AnswerFaithfulnessTests(unittest.TestCase):
    # 功能：说明包装可能变化不等于否定描述不符处理；明确否定这种推论的措辞应允许。
    def test_packaging_explanation_does_not_deny_rights(self):
        source = "厂家可能更改包装，不能确保与网站完全一致。"
        self.assertTrue(check("包装差异不作与网站描述不符处理。[E1]", source))
        self.assertFalse(check("厂家可能更改包装，不能确保与网站完全一致。[E1]", source))
        self.assertFalse(check("不能据此推断不作与网站描述不符处理。[E1]", source))

    # 功能：若来源确实明确同一判定，不因关键词一律拒绝直接转述。
    def test_explicit_source_decision_is_allowed(self):
        source = "示例条款：包装差异不作为描述不符处理。"
        self.assertFalse(check("包装差异不作为描述不符处理。[E1]", source))

    # 功能：无法确认退款时限不应引用不包含退款时限的普通售后条款。
    def test_missing_evidence_statement_does_not_get_citations(self):
        source = "商品可送厂家检测。"
        self.assertTrue(
            check("当前证据未提供退款时限，无法确认。[E1]", source, status="insufficient_evidence")
        )
        self.assertFalse(
            check(
                "商品可送厂家检测。[E1] 当前证据未提供退款时限。",
                source,
                status="insufficient_evidence",
            )
        )

    # 功能：回放真实追问答案中的状态错误；有旁支事实不等于主问题证据完整。
    def test_answered_status_cannot_hide_missing_evidence(self):
        source = "质量问题属于退换货原因。"
        text = "质量问题属于退换货原因。[E1]本轮证据未提供具体办理条件，无法确认能否办理。"
        self.assertTrue(check(text, source))
        self.assertFalse(check(text, source, status="insufficient_evidence"))

    # 功能：纯拒答可经一次受限修正清除无关引用，不伪造新政策、不无限重试。
    def test_revision_returns_citation_free_abstention(self):
        class Client:
            model = "test"
            last_usage = {}
            calls = 0

            def answer(self, question, context):
                self.calls += 1
                return ModelAnswer(
                    status="insufficient_evidence",
                    answer="当前证据未提供退款路径。[E1]",
                    citations=["E1"],
                )

            def revise(self, question, context, previous, issues):
                self.calls += 1
                return ModelAnswer(
                    status="insufficient_evidence",
                    answer="当前证据未提供退款路径，无法确认。",
                    citations=[],
                )

        e = {
            "citation_id": "E1",
            "title": "政策",
            "section": "",
            "scope": {},
            "text": "商品可送厂家检测。",
            "source_url": "",
            "required_context_ids": [],
            "review_status": "reviewed",
            "index_admission_approved": True,
            "source_information_gaps": [],
            "conflict_ids": [],
        }
        package = {
            "status": "evidence_candidates",
            "evidence": [e],
            "parents": [],
            "context": render_context([e], []),
        }
        client = Client()
        result = answer_from_evidence("退款退到哪里", package, client)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(client.calls, 2)
