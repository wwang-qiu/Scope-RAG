"""显式政策关联补充：保留必要限制，不推断未知关系或跨范围规则。"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from scope_rag.retrieval.scope_rules import scope_matches


# 功能：加载随代码发布的有向关联目录，未知版本拒绝启用。
@lru_cache(maxsize=1)
def load_relations():
    data = json.loads(Path(__file__).with_name("policy_relations.json").read_text("utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("不支持的政策关联版本")
    return data["relations"]


# 功能：核对关联两端正文和来源版本，防止切分或资料变化后继续使用旧关系。
def endpoint_matches(chunk, endpoint):
    return bool(chunk) and all(
        chunk.get(key) == endpoint.get(key)
        for key in ("chunk_id", "source_id", "body_sha256")
    ) and hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() == endpoint.get(
        "text_sha256"
    )


# 功能：仅沿初始命中的一跳显式关系补充证据，固定范围与准入，最多增加4块。
def expand_policy_relations(
    result, bundle, seller_type, category, *, allow_candidates=False,
    relations=None, max_added=4,
):
    if type(max_added) is not int or not 0 <= max_added <= 4:
        raise ValueError("关联补充上限必须为0到4")
    relations = load_relations() if relations is None else relations
    initial = list(result["hits"])
    hits = list(initial)
    known = {hit["chunk_id"] for hit in hits}
    required, trace, added = {}, [], 0
    for seed in initial:
        cid = seed["chunk_id"]
        anchor = bundle.by_id.get(cid)
        for relation in relations:
            if relation["anchor"]["chunk_id"] != cid:
                continue
            target_id = relation["target"]["chunk_id"]
            required.setdefault(cid, set()).add(target_id)
            target = bundle.by_id.get(target_id)
            reason = None
            if not endpoint_matches(anchor, relation["anchor"]) or not endpoint_matches(
                target, relation["target"]
            ):
                reason = "stale_or_missing_endpoint"
            elif anchor["source_id"] != target["source_id"]:
                reason = "cross_source_relation_blocked"
            elif not all(scope_matches(c, seller_type, category) for c in (anchor, target)):
                reason = "scope_mismatch"
            elif any(
                c.get("conflict_ids") or "〔原图文字截断〕" in c["text"]
                or (not allow_candidates and not c.get("index_admission_approved"))
                for c in (anchor, target)
            ):
                reason = "endpoint_not_eligible"
            elif target_id not in known and added >= max_added:
                reason = "expansion_limit"
            if reason is not None:
                required[cid].add(None)
            if reason is None and target_id not in known:
                hits.append(dict(target))
                known.add(target_id)
                added += 1
            trace.append({
                "relation_id": relation["relation_id"], "anchor_id": cid,
                "target_id": target_id, "relation_type": relation["relation_type"],
                "reason": relation["reason"], "status": reason or "candidate_included",
            })
    return {**result, "hits": hits}, required, trace


# 功能：预算后保持必要关联闭包；缺少限制时移除通用条款，清理孤立父上下文。
def enforce_relation_closure(evidence, parents, required, trace, skipped):
    remaining = {e["chunk_id"] for e in evidence}
    while True:
        removed = {cid for cid, targets in required.items()
                   if cid in remaining and not targets <= remaining}
        if not removed:
            break
        remaining -= removed
        skipped.extend({"chunk_id": cid, "reason": "required_relation_unavailable"}
                       for cid in sorted(removed))
    evidence = [e for e in evidence if e["chunk_id"] in remaining]
    parent_ids = {pid for e in evidence for pid in e["required_context_ids"]}
    parents = [p for p in parents if p["context_id"] in parent_ids]
    for row in trace:
        row["anchor_retained"] = row["anchor_id"] in remaining
        row["target_retained"] = row["target_id"] in remaining
    return evidence, parents
