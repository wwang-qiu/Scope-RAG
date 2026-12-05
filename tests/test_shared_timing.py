"""真实对照发现的共享时限限定回归，不把引用合法当条件完整。"""

import unittest

from scope_rag.generation.answer_checks import answer_issues
from scope_rag.generation.client import ModelAnswer


class SharedTimingTests(unittest.TestCase):
    # 功能：用当前已核对的周期条款检验共享限定表达。
    def issues(self, text):
        evidence = [
            {
                "citation_id": "E1",
                "text": "代检：7到15天、代修：30天（不含物流时间，部分商品维修周期可能延长）。",
            }
        ]
        answer = ModelAnswer(status="answered", answer=text, citations=["E1"])
        return answer_issues(answer, text, evidence, [])

    # 功能：限定只紧接代修时触发一次修正，不默认代检已经说明。
    def test_ambiguous_shared_condition(self):
        self.assertTrue(self.issues("代检7到15天。[E1]代修30天，不含物流时间。[E1]"))

    # 功能：全局限定、分别限定和统一括号限定均可接受。
    def test_explicit_shared_condition(self):
        for text in (
            "代检7到15天，代修30天，两者均不含物流时间。[E1]",
            "代检7到15天不含物流时间；代修30天不含物流时间。[E1]",
            "代检7到15天、代修30天（不含物流时间）。[E1]",
        ):
            self.assertEqual(self.issues(text), [])

    # 功能：只回答单个周期时不强迫添加无关周期信息。
    def test_single_period_not_overconstrained(self):
        self.assertEqual(self.issues("代修30天，不含物流时间。[E1]"), [])
