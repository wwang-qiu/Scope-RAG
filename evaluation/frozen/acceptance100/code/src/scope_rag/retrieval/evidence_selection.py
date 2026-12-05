"""按重排原始分数去掉弱相关尾部，必要上下文仍由后续证据闭包保留。"""

import math

from scope_rag.retrieval.adaptive import rule_based_complexity


# 功能：只筛选具有明确交叉编码分数的结果，记录选取依据；不把logit当正确概率。
def select_evidence_candidates(result, *, question="", min_logit=0.0, max_gap=3.0):
    if not math.isfinite(min_logit) or not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError("证据阈值必须有限，分差必须非负")
    hits = result.get("hits", [])
    trace = {
        "method": "cross_encoder_absolute_and_gap",
        "input_count": len(hits),
        "min_logit": min_logit,
        "max_logit_gap": max_gap,
        "score_is_probability": False,
    }
    # 比较、多事项及条件组合的必要证据可能分散，未校准前不主动缩窄。
    if question and (
        rule_based_complexity(question).strategy == "multi"
        or any(w in question for w in ("一样吗", "差别", "不同之处"))
    ):
        return {
            **result,
            "evidence_selection": {
                **trace,
                "status": "broad_query_fallback",
                "selected_count": len(hits),
                "removed": [],
            },
        }
    if not hits or any(h.get("score_type") != "cross_encoder_logit" for h in hits):
        return {
            **result,
            "evidence_selection": {
                **trace,
                "status": "not_applicable",
                "selected_count": len(hits),
                "removed": [],
            },
        }
    scores = [h.get("score") for h in hits]
    if any(
        isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s)
        for s in scores
    ):
        raise ValueError("候选重排分数非法")
    best = max(scores)
    threshold = max(min_logit, best - max_gap)
    kept = [h for h in hits if h["score"] >= threshold]
    # 原始logit未经任务级校准，不能把负数直接判为无证据。
    # 仅保留第一候选供后续证据/生成核验，不声称该候选一定能回答。
    low_confidence_fallback = not kept
    if low_confidence_fallback:
        kept = [max(hits, key=lambda h: h["score"])]
    kept_ids = {h["chunk_id"] for h in kept}
    removed = [
        {"chunk_id": h["chunk_id"], "score": h["score"], "reason": "below_relevance_threshold"}
        for h in hits
        if h["chunk_id"] not in kept_ids
    ]
    return {
        **result,
        "hits": kept,
        "evidence_selection": {
            **trace,
            "status": "low_confidence_candidate" if low_confidence_fallback else "selected",
            "threshold": threshold,
            "top_logit": best,
            "requires_relevance_verification": low_confidence_fallback,
            "selected_count": len(kept),
            "removed": removed,
            "note": "只减少弱相关种子；后续仍需补必需父上下文和已登记例外，未证明语义充分。",
        },
    }
