"""回放多引用条件错配，验证一次修正上限与实际调用量。"""

import unittest

from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.evidence_v2 import render_context
from scope_rag.pipelines.qa_v2 import answer_from_evidence


class RevisingClient:
    model = "test"

    def __init__(self, fixed):
        self.fixed = fixed
        self.calls = 0
        self.last_usage = {}

    # 功能：首次模拟实际发现的错误，把安装限制错误挂在通用条款引用后。
    def answer(self, question, context):
        self.calls += 1
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return ModelAnswer(
            status="answered",
            answer="安装后不支持无理由退货。[E1] 七日内要求商品完好；安装后不符合该条件。[E2]",
            citations=["E1", "E2"],
        )

    # 功能：只模拟一次修正调用，记录反馈供测试核查。
    def revise(self, question, context, previous, issues):
        self.calls += 1
        self.issues = issues
        self.last_usage = {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}
        return ModelAnswer(
            status="answered",
            answer=self.fixed,
            citations=["E1", "E2"] if "[E2]" in self.fixed else ["E1"],
        )


class AnswerRevisionTests(unittest.TestCase):
    # 功能：构造直接安装条款与通用完好条款，避免把所有引用混为同一依据。
    def package(self):
        evidence = []
        for cid, text in [
            ("E1", "安装后不支持无理由退货。"),
            ("E2", "7日内商品完好可申请无理由退货。"),
        ]:
            evidence.append(
                {
                    "citation_id": cid,
                    "text": text,
                    "title": "政策",
                    "scope": {},
                    "section": "",
                    "source_url": "",
                    "required_context_ids": [],
                    "review_status": "reviewed",
                    "index_admission_approved": True,
                    "source_information_gaps": [],
                    "conflict_ids": [],
                }
            )
        return {
            "status": "evidence_candidates",
            "evidence": evidence,
            "parents": [],
            "context": render_context(evidence, []),
        }

    # 功能：触发条件引用错配会修正一次，成功后返回原可信来源并累计两次调用用量。
    def test_one_revision_and_usage(self):
        client = RevisingClient("安装后不支持无理由退货。[E1]")
        result = answer_from_evidence("安装后能退吗", self.package(), client)
        self.assertEqual(client.calls, 2)
        self.assertIn("安装", client.issues[0])
        self.assertEqual(result["generation_calls"], 2)
        self.assertEqual(result["usage"]["total_tokens"], 39)
        self.assertEqual(len(result["sources"]), 1)

    # 功能：修正后仍错误时停止，不能无限循环或返回不合格答案。
    def test_second_failure_stops(self):
        client = RevisingClient("安装后不符合商品完好条件。[E2] 安装后不能退。[E1]")
        with self.assertRaisesRegex(ValueError, "句内引用"):
            answer_from_evidence("安装后能退吗", self.package(), client)
        self.assertEqual(client.calls, 2)
