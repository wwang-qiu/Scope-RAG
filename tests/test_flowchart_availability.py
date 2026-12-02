"""区分范围内无可用流程图与召回未命中，不把资料未提供说成原图缺失。"""

import unittest
from unittest.mock import Mock

from scope_rag.pipelines.qa_v2 import answer_from_evidence, flowchart_unavailable


class FlowchartAvailabilityTests(unittest.TestCase):
    # 功能：范围内没有可用流程图时直接说明证据边界，不调用模型。
    def test_missing_diagram_skips_generation(self):
        client = Mock()
        package = {
            "status": "evidence_candidates",
            "evidence": [{"text": "其他条款"}],
            "flowchart_coverage": {"eligible_edges_in_scope": 0},
        }
        result = answer_from_evidence("流程图中审核关闭后下一步是什么", package, client)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["generation_calls"], 0)
        self.assertEqual(result["sources"], [])
        self.assertNotIn("图中未展示", result["answer"])
        client.answer.assert_not_called()

    # 功能：只有Top-K没返回图不触发无图结论，必须有整个范围的统计。
    def test_no_guess_from_empty_hits(self):
        self.assertFalse(flowchart_unavailable("问流程图", {"evidence": []}))
        self.assertFalse(
            flowchart_unavailable(
                "问流程图", {"flowchart_coverage": {"eligible_edges_in_scope": 3}}
            )
        )

    # 功能：同范围普通正文问题不受流程图排除影响。
    def test_paragraph_question_remains_enabled(self):
        self.assertFalse(
            flowchart_unavailable(
                "电脑质量问题如何退换修", {"flowchart_coverage": {"eligible_edges_in_scope": 0}}
            )
        )
