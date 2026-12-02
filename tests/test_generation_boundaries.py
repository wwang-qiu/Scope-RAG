"""回放真实失败类型，确保不把缺少限定或自相矛盾的答案返回为正常结果。"""

import unittest
from unittest.mock import Mock

from scope_rag.generation.client import ModelAnswer
from scope_rag.generation.evidence_v2 import render_context
from scope_rag.pipelines.qa_v2 import answer_from_evidence


class GenerationBoundaryTests(unittest.TestCase):
    # 功能：构造真实引用校验所需的最小证据包，用模型替身回放失败答案。
    def run_answer(self, source_text, response_text, status="answered"):
        evidence = {
            "citation_id": "E1",
            "title": "政策",
            "section": "限制",
            "scope": {},
            "text": source_text,
            "source_url": "https://help.jd.com/test",
            "required_context_ids": [],
            "review_status": "user_reviewed_current_snapshot",
            "index_admission_approved": True,
            "source_information_gaps": [],
            "conflict_ids": [],
        }
        package = {
            "status": "evidence_candidates",
            "evidence": [evidence],
            "parents": [],
            "context": render_context([evidence], []),
        }
        client = Mock(model="test", last_usage={})
        client.answer.return_value = ModelAnswer(
            status=status, answer=response_text, citations=["E1"]
        )
        return answer_from_evidence("问题", package, client)

    # 功能：禁止遗漏具体商品详情页限定，允许保留该限定的直接回答。
    def test_detail_page_qualifier(self):
        source = "安装后不支持无理由退货，具体以商品详情页面标注为准。"
        with self.assertRaisesRegex(ValueError, "详情页限定"):
            self.run_answer(source, "安装后不能无理由退货。[E1]")
        result = self.run_answer(source, "安装后不支持无理由退货，具体以商品详情页标注为准。[E1]")
        self.assertEqual(result["status"], "answered")

    # 功能：证据未展示流程时允许说明无法确认，拒绝先否定再表示无法确认。
    def test_uncertainty_is_not_denial(self):
        with self.assertRaisesRegex(ValueError, "确定否定"):
            self.run_answer("上门换新是单列分支。", "不是。图中未展示，不能推断一定进入登记。[E1]")
        result = self.run_answer(
            "上门换新是单列分支。",
            "图中未展示后续步骤，无法确认是否进入登记。[E1]",
            status="insufficient_evidence",
        )
        self.assertEqual(result["status"], "insufficient_evidence")

    # 功能：Markdown换行和列表不会破坏引用校验，且可选路径原样保留。
    def test_markdown_keeps_citations_and_optional_path(self):
        source = "需返回商品检测；如需自行确认故障，可以到厂家检测。"
        text = (
            "### 办理条件\n- 需返回商品检测。[E1]\n\n"
            "### 可选的检测方式\n- 如需自行确认故障，可以到厂家检测。[E1]"
        )
        result = self.run_answer(source, text)
        self.assertEqual(result["answer"], text)
        self.assertEqual(len(result["sources"]), 1)
