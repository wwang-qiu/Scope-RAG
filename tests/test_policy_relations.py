"""验证条件关联补充的版本、范围、预算闭包与真实快照端点。"""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.retrieval.policy_relations import (
    endpoint_matches,
    expand_policy_relations,
    load_relations,
)


class PolicyRelationTests(unittest.TestCase):
    # 功能：建立能通过原文和父单元校验的最小资料，避免依赖数据库和外部模型。
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        raw = "规则原文".encode()
        (self.root / "body.md").write_bytes(raw)
        self.chunks, self.parents = {}, {}
        for cid, text in (("base", "七日内完好可申请退货"), ("limit", "安装后不支持无理由退货")):
            self.parents[cid] = {"source_id": "source", "text": text}
            self.chunks[cid] = {
                "chunk_id": cid, "source_id": "source", "title": "规则", "section": "条件",
                "text": text, "source_url": "https://example.com/policy",
                "scope": {"seller_type": "self_operated", "product_category": "automotive"},
                "body_path": "body.md", "body_sha256": hashlib.sha256(raw).hexdigest(),
                "locator": {"preview_span": {"start": 0, "end": 4}},
                "complete_unit_id": cid, "unit_span": {"start": 0, "end": len(text)},
                "required_parent_ids": [], "review_status": "reviewed",
                "index_admission_approved": True, "conflict_ids": [],
            }
        self.bundle = SimpleNamespace(by_id=self.chunks, parents=self.parents)
        # 功能：测试关系锁定正文与来源快照，不通过关键词猜测关联。
        def endpoint(cid):
            c = self.chunks[cid]
            return {k: c[k] for k in ("chunk_id", "source_id", "body_sha256")} | {
                "text_sha256": hashlib.sha256(c["text"].encode()).hexdigest()
            }
        self.relations = [{"relation_id": "r1", "anchor": endpoint("base"),
                           "target": endpoint("limit"), "relation_type": "exception",
                           "reason": "补充安装限制"}]

    # 功能：在可控预算下执行真实证据组装，测试补充能力的开关对照。
    def assemble(self, **kwargs):
        return assemble_policy_evidence(
            {"hits": [deepcopy(self.chunks["base"])]}, self.bundle, self.root,
            seller_type="self_operated", category="automotive", count_tokens=len,
            policy_relations=self.relations, max_reference_tokens=10000, **kwargs,
        )

    # 功能：基线只含通用条款，启用关联后补入限制并返回可追溯关系。
    def test_expansion_and_ablation(self):
        baseline = self.assemble(expand_relations=False)
        expanded = self.assemble()
        self.assertEqual(len(baseline["evidence"]), 1)
        self.assertEqual([e["chunk_id"] for e in expanded["evidence"]], ["base", "limit"])
        self.assertTrue(expanded["policy_relation_expansion"][0]["target_retained"])
        self.assertIn("安装后不支持", expanded["context"])

    # 功能：关联目标单独超预算时，通用条款也必须撤回，不能缺限制强答。
    def test_atomic_relation_budget(self):
        baseline = self.assemble(expand_relations=False)
        budget = baseline["budget"]["character_count"] + 5
        result = self.assemble(max_chars=budget)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["context"], "")
        self.assertTrue(any(s["reason"] == "required_relation_unavailable"
                            for s in result["skipped"]))

    # 功能：正文变化或端点丢失导致旧关系失效，不静默使用原通用条款。
    def test_stale_or_missing(self):
        self.chunks["limit"]["text"] += "内容变化"
        self.assertEqual(self.assemble()["evidence"], [])
        del self.chunks["limit"]
        self.assertEqual(self.assemble()["evidence"], [])

    # 功能：即便目标本身在检索结果中，失效关联也不能被误判为通过校验。
    def test_stale_existing_target(self):
        self.relations[0]["target"]["text_sha256"] = "wrong"
        _, required, trace = expand_policy_relations(
            {"hits": list(self.chunks.values())}, self.bundle, "self_operated", "automotive",
            relations=self.relations,
        )
        self.assertIn(None, required["base"])
        self.assertEqual(trace[0]["status"], "stale_or_missing_endpoint")

    # 功能：关联不能突破范围、准入、冲突和截断隔离，开发模式也不解除冲突。
    def test_scope_and_admission(self):
        self.chunks["limit"]["scope"]["product_category"] = "computer"
        self.assertEqual(self.assemble()["evidence"], [])
        self.chunks["limit"]["scope"]["product_category"] = "automotive"
        self.chunks["limit"]["index_admission_approved"] = False
        self.assertEqual(self.assemble()["evidence"], [])
        self.assertEqual(len(self.assemble(allow_candidates=True)["evidence"]), 2)
        self.chunks["limit"]["conflict_ids"] = ["conflict"]
        self.assertEqual(self.assemble(allow_candidates=True)["evidence"], [])

    # 功能：已有目标不重复添加；限制新增数，且不会递归展开新补充条款。
    def test_dedup_limit_and_one_hop(self):
        response, _, _ = expand_policy_relations(
            {"hits": list(self.chunks.values())}, self.bundle, "self_operated", "automotive",
            relations=self.relations,
        )
        self.assertEqual(len(response["hits"]), 2)
        reverse = deepcopy(self.relations[0])
        reverse["anchor"], reverse["target"] = reverse["target"], reverse["anchor"]
        _, required, _ = expand_policy_relations(
            {"hits": [self.chunks["base"]]}, self.bundle, "self_operated", "automotive",
            relations=[*self.relations, reverse], max_added=0,
        )
        self.assertNotIn("limit", required)
        self.assertIn(None, required["base"])

    # 功能：锁定八条实际关联两端与当前语料一致，发现陈旧目录就提醒维护。
    def test_current_catalog(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data/processed/chunks/chunks.json"
        if not path.exists():
            self.skipTest("未提供本地语料，端点完整性由部署检查验证")
        chunks = {c["chunk_id"]: c for c in json.loads(path.read_text("utf-8"))["chunks"]}
        relations = load_relations()
        self.assertEqual(len(relations), 8)
        for row in relations:
            for key in ("anchor", "target"):
                endpoint = row[key]
                self.assertTrue(endpoint_matches(chunks.get(endpoint["chunk_id"]), endpoint))
                self.assertTrue(chunks[endpoint["chunk_id"]]["index_admission_approved"])
