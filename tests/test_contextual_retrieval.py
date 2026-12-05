"""检查章节限定的范围、预算、去重和排序，防止跨来源串条款。"""

import unittest
from types import SimpleNamespace

from scope_rag.retrieval.contextual import add_section_context


class ContextualRetrievalTests(unittest.TestCase):
    def chunk(
        self,
        cid,
        kind="paragraph",
        text="具体是否支持以商品详情页展示为准。",
        section="A",
        source="doc",
        admitted=True,
    ):
        return {
            "chunk_id": cid,
            "kind": kind,
            "text": text,
            "section": section,
            "source_id": source,
            "scope": {"seller_type": "third_party", "product_category": "all"},
            "index_admission_approved": admitted,
            "conflict_ids": [],
        }

    def test_contexts_after_anchor_and_no_duplicates(self):
        row = self.chunk("row", "table_row", "表格分类")
        note = self.chunk("note")
        result = {"hits": [row, note, self.chunk("other", "table_row", "其他分类")]}
        out = add_section_context(
            result, SimpleNamespace(chunks=[row, note]), "third_party", "all", top_k=3
        )
        self.assertEqual([h["chunk_id"] for h in out["hits"]], ["row", "note", "other"])
        self.assertEqual(out["hits"][1]["score_type"], "section_dependency")
        self.assertNotIn("score_type", note)
        self.assertNotIn("rank", row)

    def test_cross_section_source_and_unreviewed_excluded(self):
        row = self.chunk("row", "table_row", "分类")
        candidates = [
            self.chunk("other_section", section="B"),
            self.chunk("other_source", source="x"),
            self.chunk("pending", admitted=False),
        ]
        out = add_section_context(
            {"hits": [row]}, SimpleNamespace(chunks=[row, *candidates]), "third_party", "all"
        )
        self.assertEqual(len(out["hits"]), 1)

    def test_top_k_budget_and_no_qualifier_guess(self):
        row = self.chunk("row", "table_row", "分类")
        notes = [self.chunk("one"), self.chunk("two")]
        out = add_section_context(
            {"hits": [row]}, SimpleNamespace(chunks=[row, *notes]), "third_party", "all", top_k=2
        )
        self.assertEqual(len(out["hits"]), 2)
        ordinary = self.chunk("ordinary", text="本周客服电话说明")
        out = add_section_context(
            {"hits": [row]}, SimpleNamespace(chunks=[row, ordinary]), "third_party", "all"
        )
        self.assertEqual(len(out["hits"]), 1)

    def test_explicit_document_scope_but_not_local_choice(self):
        row = self.chunk("row", "table_row", "标准", section="第四条")
        global_note = self.chunk(
            "global", text="具体商品是否支持无理由退货以商品详情页展示为准。", section="第三条"
        )
        local_note = self.chunk(
            "local", text="注：针对上述商品商家可以选择适用。", section="第三条"
        )
        out = add_section_context(
            {"hits": [row]},
            SimpleNamespace(chunks=[row, global_note, local_note]),
            "third_party",
            "all",
        )
        self.assertEqual([h["chunk_id"] for h in out["hits"]], ["row", "global"])

    def test_qualifier_anchor_gets_missing_global_rule(self):
        anchor = self.chunk("choice", text="注：针对上述商品商家可以选择适用。")
        note = self.chunk("detail", text="具体商品是否支持七天退货以商品详情页展示为准。")
        out = add_section_context(
            {"hits": [anchor]}, SimpleNamespace(chunks=[anchor, note]), "third_party", "all"
        )
        self.assertEqual([h["chunk_id"] for h in out["hits"]], ["choice", "detail"])


if __name__ == "__main__":
    unittest.main()
