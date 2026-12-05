"""动态选择种子不改变候选，不丢必需上下文/例外，不用概率冒充logit。"""

import unittest
from copy import deepcopy

import test_evidence as parent_fixtures
import test_policy_relations as relation_fixtures

from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.retrieval.evidence_selection import select_evidence_candidates


class EvidenceSelectionTests(unittest.TestCase):
    # 功能：构造只含排序元数据的候选，用于验证选择算法本身。
    def result(self, scores):
        return {
            "hits": [
                {"chunk_id": str(i), "score": s, "score_type": "cross_encoder_logit"}
                for i, s in enumerate(scores)
            ]
        }

    # 功能：绝对阈值和分差只筛弱尾部，不修改原列表、正文或候选排名。
    def test_tail_and_input_immutable(self):
        result = self.result([8.0, 6.0, 2.0, -1.0])
        original = deepcopy(result)
        chosen = select_evidence_candidates(result)
        self.assertEqual([h["chunk_id"] for h in chosen["hits"]], ["0", "1"])
        self.assertEqual(result, original)
        self.assertFalse(chosen["evidence_selection"]["score_is_probability"])

    # 功能：复杂问题保留宽证据，不能为了精确率丢比较条件。
    def test_multi_aspect_fallback(self):
        result = self.result([8.0, -8.0])
        for question in ["退货和换货赠品处理的区别是什么", "这两种方式后果一样吗"]:
            self.assertEqual(
                select_evidence_candidates(result, question=question)["hits"], result["hits"]
            )

    # 功能：没有明确重排分数的旧检索结果不被当成logit误筛。
    def test_unknown_score_type_keeps_hits(self):
        result = {"hits": [{"chunk_id": "a", "score": 0.01, "score_type": "rrf"}]}
        self.assertEqual(select_evidence_candidates(result)["hits"], result["hits"])

    # 功能：负logit不等于无证据，保留候选核验；真实空输入仍为空。
    def test_empty_and_negative(self):
        result = select_evidence_candidates(self.result([-2.0, -3.0]))
        self.assertEqual([h["chunk_id"] for h in result["hits"]], ["0"])
        self.assertTrue(result["evidence_selection"]["requires_relevance_verification"])
        self.assertEqual(result["evidence_selection"]["status"], "low_confidence_candidate")
        self.assertEqual(select_evidence_candidates({"hits": []})["hits"], [])

    # 功能：非法分数与阈值显式失败，不静默当高相关。
    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            select_evidence_candidates(self.result([float("nan")]))
        with self.assertRaises(ValueError):
            select_evidence_candidates(self.result([1.0]), max_gap=-1)

    # 功能：被分数筛掉的必需例外仍由版本锁定的关联闭包补回。
    def test_required_exception_restored(self):
        f = relation_fixtures.PolicyRelationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        hits = [
            {**f.chunks[cid], "score": score, "score_type": "cross_encoder_logit"}
            for cid, score in [("base", 8.0), ("limit", -2.0)]
        ]
        result = select_evidence_candidates({"hits": hits})
        self.assertEqual(len(result["hits"]), 1)
        package = assemble_policy_evidence(
            result,
            f.bundle,
            f.root,
            seller_type="self_operated",
            category="automotive",
            count_tokens=len,
            max_reference_tokens=10000,
            policy_relations=f.relations,
        )
        self.assertEqual({e["chunk_id"] for e in package["evidence"]}, {"base", "limit"})

    # 功能：筛掉其他逻辑行不能连带删除保留行所依赖的共享父条件。
    def test_shared_parent_retained(self):
        f = parent_fixtures.EvidenceTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        hits = [
            {**f.chunks[cid], "score": score, "score_type": "cross_encoder_logit"}
            for cid, score in [("a", 8.0), ("b", -2.0)]
        ]
        package = assemble_policy_evidence(
            select_evidence_candidates({"hits": hits}),
            f.bundle,
            f.root,
            seller_type="self_operated",
            category="auto",
            count_tokens=len,
            allow_candidates=True,
            max_reference_tokens=10000,
            expand_relations=False,
        )
        self.assertEqual(len(package["evidence"]), 1)
        self.assertEqual(len(package["parents"]), 1)
        self.assertIn("必须保持包装完好", package["context"])


if __name__ == "__main__":
    unittest.main()
