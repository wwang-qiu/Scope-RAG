"""有界retrieve→grade→rewrite循环；改编依据见THIRD_PARTY_NOTICES.md。"""

from scope_rag.generation.planning import GRADE_PROMPT, GradeResult
from scope_rag.pipelines.qa import flowchart_unavailable


class SelfRAGLoop:
    # 功能：注入检索、候选合并重排、证据组装和评估器，不直接修改业务范围。
    def __init__(self, search, merge, assemble, client_factory, max_hops=3):
        if not 1 <= max_hops <= 3:
            raise ValueError("检索轮数必须为1到3")
        self.search, self.merge, self.assemble = search, merge, assemble
        self.client_factory, self.max_hops = client_factory, max_hops

    # 功能：累计去重候选；证据足够、查询重复、没有新证据或到达上限时停止。
    def retrieve(self, query):
        accumulated = {}
        current_query, seen_queries = query, set()
        trace, last_grade, stop = [], None, "max_rounds"
        package = None
        for hop in range(1, self.max_hops + 1):
            if current_query in seen_queries:
                stop = "repeated_query"
                break
            seen_queries.add(current_query)
            result = self.search(current_query)
            new_ids = set()
            for candidate in result["hits"]:
                cid = candidate["chunk_id"]
                if cid not in accumulated:
                    new_ids.add(cid)
                accumulated[cid] = candidate
            merged = self.merge(query, list(accumulated.values()), result)
            package = self.assemble(merged)
            row = {
                "round": hop,
                "policy_relation_expansion": package.get("policy_relation_expansion", []),
                "query": current_query,
                "retrieved_ids": [h["chunk_id"] for h in result["hits"]],
                "new_evidence_count": len(new_ids),
                "assembled_ids": [e["chunk_id"] for e in package.get("evidence", [])],
            }
            trace.append(row)
            if flowchart_unavailable(query, package):
                stop = "flowchart_unavailable"
                break
            if hop > 1 and not new_ids:
                stop = "no_new_evidence"
                break
            try:
                grade = self.client_factory().control_json(
                    "grade",
                    GRADE_PROMPT,
                    {"question": query, "evidence": package.get("context") or "(empty)"},
                    GradeResult,
                )
            except ValueError:
                # 评估失败不能把“召回到文字”默认为“证据充足”。
                row["assessment"] = "failed"
                stop = "assessment_failed"
                break
            last_grade = grade
            row.update(
                sufficient=grade.sufficient,
                relevant=grade.relevant,
                missing_aspect=grade.missing_aspect,
            )
            if grade.sufficient:
                stop = "sufficient"
                break
            suggestions = [q for q in grade.queries if q not in seen_queries]
            if not suggestions:
                stop = "no_new_query"
                break
            current_query = suggestions[0]
        return package, {
            "retrieval_rounds": len(trace),
            "trace": trace,
            "stop_reason": stop,
            "evidence_assessment": "sufficient" if stop == "sufficient" else "insufficient",
            "missing_aspect": last_grade.missing_aspect if last_grade else "证据完整性未确认",
        }
