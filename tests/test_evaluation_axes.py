"""验证四轴口径、防止标准答案泄漏及空分母高分。"""

import unittest

from scope_rag.evaluation_axes import FactsReview, facts_payload, summarize_axes, validate_facts


class EvaluationAxesTests(unittest.TestCase):
    def test_facts_judge_never_sees_gold(self):
        case = {
            "question": "能退吗",
            "gold_evidence": [{"text": "SECRET GOLD"}],
            "answerable": True,
        }
        self.assertEqual(
            facts_payload(case, "无法确认", []),
            {"question": "能退吗", "answer": "无法确认", "generation_evidence": []},
        )

    def test_pure_refusal_is_not_perfect_faithfulness(self):
        result = summarize_axes(
            [
                {
                    "facts_review": {
                        "answer_kind": "refusal",
                        "refusal": "appropriate",
                        "claims": [],
                    },
                    "task_review": {
                        "correctness": "incorrect",
                        "completeness": "incomplete",
                        "refusal": "appropriate",
                    },
                }
            ]
        )
        self.assertIsNone(result["faithfulness"])
        self.assertIsNone(result["model_unsupported_answer_rate"])
        self.assertEqual(result["correct_over_reviewed"], 0)
        self.assertEqual(result["appropriate_refusal_rate"], 1)

    def test_failed_and_unknown_not_silent_success(self):
        result = summarize_axes(
            [
                {},
                {
                    "facts_review": {
                        "answer_kind": "factual",
                        "refusal": "not_applicable",
                        "claims": [{"label": "supported"}, {"label": "unknown"}],
                    },
                    "task_review": {
                        "correctness": "unknown",
                        "completeness": "unknown",
                        "refusal": "unknown",
                    },
                },
            ]
        )
        self.assertEqual(result["faithfulness"], 0.5)
        self.assertEqual(result["facts_unreviewed"], 1)
        self.assertEqual(result["unknown_correctness"], 1)
        self.assertEqual(result["correct_over_reviewed"], 0)

    def test_extractively_faithful_can_be_incomplete(self):
        result = summarize_axes(
            [
                {
                    "facts_review": {
                        "answer_kind": "extraction",
                        "refusal": "not_applicable",
                        "claims": [{"label": "supported"}],
                    },
                    "task_review": {
                        "correctness": "incorrect",
                        "completeness": "incomplete",
                        "refusal": "not_applicable",
                    },
                }
            ]
        )
        self.assertEqual(result["faithfulness"], 1)
        self.assertEqual(result["complete_over_reviewed"], 0)

    def test_unknown_not_confirmed_hallucination(self):
        result = summarize_axes(
            [
                {
                    "facts_review": {
                        "answer_kind": "factual",
                        "refusal": "not_applicable",
                        "claims": [{"label": "unknown"}],
                    }
                }
            ]
        )
        self.assertEqual(result["faithfulness"], 0)
        self.assertEqual(result["unknown_claims"], 1)
        self.assertEqual(result["model_unsupported_answer_rate"], 0)

    def test_quotes_must_be_real_and_unique(self):
        for quotes in [["不存在"], ["七天", "七天"]]:
            review = FactsReview(
                answer_kind="factual",
                refusal="not_applicable",
                claims=[{"quote": q, "label": "supported", "reason": "例子"} for q in quotes],
                reason="例子",
            )
            with self.assertRaises(ValueError):
                validate_facts(review, "七天退货")

    def test_factual_answer_cannot_hide_claims(self):
        with self.assertRaises(ValueError):
            validate_facts(
                FactsReview(
                    answer_kind="factual", refusal="not_applicable", claims=[], reason="例子"
                ),
                "七天可退",
            )

    def test_no_review_is_not_zero_hallucination(self):
        result = summarize_axes([{}])
        self.assertIsNone(result["faithfulness"])
        self.assertIsNone(result["correct_over_reviewed"])


if __name__ == "__main__":
    unittest.main()
