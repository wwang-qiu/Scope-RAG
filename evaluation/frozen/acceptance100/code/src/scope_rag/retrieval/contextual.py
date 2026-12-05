"""结构限定补召回：同来源同章节的通用说明与表格行一起返回。"""

from scope_rag.retrieval.scope_rules import scope_matches


def is_section_qualifier(chunk):
    """只识别短正文中的适用限定或明确商家选择说明，不猜测跨章节关联。"""
    text = chunk.get("text", "")
    return (
        chunk.get("kind") == "paragraph"
        and len(text) <= 300
        and (
            ("以" in text and "为准" in text and "详情页" in text)
            or ("针对上述" in text and "选择" in text and "适用" in text)
        )
    )


def add_section_context(result, bundle, seller_type, category, *, top_k=5, allow_candidates=False):
    """保留第一命中，将表格所属章节的限定排在其后；不修改快照或扩大业务范围。"""
    hits = result.get("hits", [])
    if (
        not hits
        or top_k < 2
        or not (hits[0].get("kind") == "table_row" or is_section_qualifier(hits[0]))
    ):
        return {**result, "section_context": {"status": "not_applicable", "added_ids": []}}
    anchor = hits[0]
    # 明确面向所有“具体商品”的详情页限定可覆盖同文档；商家选择等注解仍限本章节。
    # 不把局部“上述”注释扩展到其他表。
    contexts = [
        c
        for c in bundle.chunks
        if c["source_id"] == anchor["source_id"]
        and (
            c.get("section") == anchor.get("section")
            or c.get("text", "").startswith("具体商品是否支持")
        )
        and c["chunk_id"] != anchor["chunk_id"]
        and is_section_qualifier(c)
        and scope_matches(c, seller_type, category)
        and (allow_candidates or c.get("index_admission_approved"))
        and not c.get("conflict_ids")
        and "〔原图文字截断〕" not in c["text"]
    ]
    contexts = contexts[: min(2, top_k - 1)]
    if not contexts:
        return {**result, "section_context": {"status": "no_qualifier", "added_ids": []}}
    promoted = [
        {
            **c,
            "score": None,
            "score_type": "section_dependency",
            "anchor_chunk_id": anchor["chunk_id"],
        }
        for c in contexts
    ]
    ordered = []
    seen = set()
    for hit in [anchor, *promoted, *hits[1:]]:
        if hit["chunk_id"] not in seen:
            seen.add(hit["chunk_id"])
            ordered.append({**hit, "rank": len(ordered) + 1})
    return {
        **result,
        "hits": ordered[:top_k],
        "method": result.get("method", "") + "_section_context",
        "section_context": {
            "status": "included",
            "anchor_id": anchor["chunk_id"],
            "added_ids": [c["chunk_id"] for c in contexts],
            "note": "结构依赖排序，不是交叉编码模型相关性分数；单列评测。",
        },
    }


class ContextualPolicySearch:
    """包装已有重排器，复用检索、合并与范围约束，增加章节依赖证据。"""

    def __init__(self, retriever):
        """绑定同一知识库快照，不创建第二套正文或索引。"""
        self.retriever = retriever
        self.bundle = retriever.bundle
        self.collection = retriever.collection

    def search(self, question, encoder, seller_type, category, top_k=5, allow_candidates=False):
        """原重排结果补章节限定；保留原排序元数据供追踪。"""
        result = self.retriever.search(
            question, encoder, seller_type, category, top_k, allow_candidates
        )
        result["retrieval_scope"] = {
            "seller_type": seller_type,
            "category": category,
            "allow_candidates": allow_candidates,
        }
        return add_section_context(
            result,
            self.bundle,
            seller_type,
            category,
            top_k=top_k,
            allow_candidates=allow_candidates,
        )

    def merge_candidates(self, question, hits, result):
        """多轮仍先对原问题统一重排，再由下一轮search提供必要限定。"""
        merged = self.retriever.merge_candidates(question, hits, result)
        scope = result.get("retrieval_scope")
        if not scope:
            return merged
        return add_section_context(
            merged,
            self.bundle,
            scope["seller_type"],
            scope["category"],
            top_k=10,
            allow_candidates=scope["allow_candidates"],
        )
