"""把重排结果组装成带引用和必需父上下文的候选证据，不调用生成模型。"""

import hashlib
import json
from pathlib import Path

from scope_rag.context import compress_reference_context
from scope_rag.retrieval.policy_relations import (
    enforce_relation_closure,
    expand_policy_relations,
)
from scope_rag.retrieval.scope_rules import scope_matches


# 功能：把正文、来源和审核限定序列化为证据数据；共享父上下文仅出现一次。
def render_context(evidence, parents):
    # 定位、文件哈希保留在证据包中用于核查，不重复占用生成模型的上下文。
    fields = (
        "citation_id",
        "title",
        "section",
        "scope",
        "text",
        "source_url",
        "required_context_ids",
        "review_status",
        "index_admission_approved",
        "source_information_gaps",
        "source_interpretation_notes",
        "conflict_ids",
    )
    payload = {
        "evidence": [{key: item.get(key, []) for key in fields} for item in evidence],
        "required_parent_contexts": [
            {"context_id": p["context_id"], "text": p["text"]} for p in parents
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


# 功能：验证候选及来源，补齐必需父上下文，按排名整条装入预算并保留跳过原因。
def assemble_policy_evidence(
    result,
    bundle,
    root: Path,
    *,
    seller_type,
    category,
    count_tokens,
    allow_candidates=False,
    max_reference_tokens=3000,
    max_chars=12000,
    policy_relations=None,
    expand_relations=True,
):
    if (
        type(max_reference_tokens) is not int
        or max_reference_tokens < 1
        or type(max_chars) is not int
        or max_chars < 1
    ):
        raise ValueError("证据预算必须为正整数")
    if not seller_type or not category:
        return {
            "status": "needs_clarification",
            "evidence": [],
            "parents": [],
            "context": "",
            "missing_fields": [
                k for k, v in (("seller_type", seller_type), ("category", category)) if not v
            ],
        }
    if seller_type not in {"self_operated", "third_party"}:
        return {
            "status": "needs_clarification",
            "evidence": [],
            "parents": [],
            "context": "",
            "reason": "商家适用范围尚未明确，不能把mixed来源视为通用规则",
        }
    relation_required, relation_trace = {}, []
    if expand_relations:
        result, relation_required, relation_trace = expand_policy_relations(
            result,
            bundle,
            seller_type,
            category,
            allow_candidates=allow_candidates,
            relations=policy_relations,
        )
    root = root.resolve()
    evidence, parents, skipped = [], {}, []
    visited = set()
    source_cache = {}
    for hit in result["hits"]:
        cid = hit["chunk_id"]
        if cid in visited:
            continue
        visited.add(cid)
        if cid not in bundle.by_id:
            raise ValueError("命中知识块不在当前快照")
        chunk = bundle.by_id[cid]
        if any(hit.get(key) != value for key, value in chunk.items()):
            raise ValueError("命中正文或元数据已偏离候选快照")
        if not scope_matches(chunk, seller_type, category):
            raise ValueError("候选证据超出本轮明确范围")
        reason = None
        if not chunk["index_admission_approved"] and not allow_candidates:
            reason = "not_admitted"
        elif chunk.get("conflict_ids"):
            reason = "unresolved_policy_conflict"
        elif "〔原图文字截断〕" in chunk["text"]:
            reason = "incomplete_source_text"
        if reason:
            skipped.append({"chunk_id": cid, "reason": reason})
            continue
        path = (root / chunk["body_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("证据原文路径越界")
        if path not in source_cache:
            raw = path.read_bytes()
            source_cache[path] = (
                hashlib.sha256(raw).hexdigest(),
                raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"),
            )
        digest, body = source_cache[path]
        if digest != chunk["body_sha256"]:
            raise ValueError("证据原文已变化，需重新解析建库")
        span = chunk["locator"]["preview_span"]
        if (
            type(span["start"]) is not int
            or type(span["end"]) is not int
            or not 0 <= span["start"] < span["end"] <= len(body)
        ):
            raise ValueError("证据原文定位非法")
        unit = bundle.parents.get(chunk["complete_unit_id"])
        unit_span = chunk["unit_span"]
        if (
            type(unit_span["start"]) is not int
            or type(unit_span["end"]) is not int
            or not unit
            or not 0 <= unit_span["start"] < unit_span["end"] <= len(unit["text"])
        ):
            raise ValueError("逻辑单元定位非法")
        if (
            not unit
            or unit["source_id"] != chunk["source_id"]
            or unit["text"][unit_span["start"] : unit_span["end"]] != chunk["text"]
        ):
            raise ValueError("知识块与完整逻辑单元不一致")
        proposed_parents = dict(parents)
        required = []
        for pid in chunk["required_parent_ids"]:
            parent = bundle.parents.get(pid)
            if not parent or parent["source_id"] != chunk["source_id"]:
                raise ValueError("必需父上下文缺失或跨来源")
            if not parent["text"].strip():
                raise ValueError("必需父上下文正文为空")
            if pid not in proposed_parents:
                proposed_parents[pid] = {
                    "context_id": f"P{len(proposed_parents) + 1}",
                    "parent_id": pid,
                    "source_id": parent["source_id"],
                    "text": parent["text"],
                    "locator": parent["locator"],
                }
            required.append(proposed_parents[pid]["context_id"])
        item = {
            "citation_id": f"E{len(evidence) + 1}",
            "chunk_id": cid,
            "title": chunk["title"],
            "section": chunk["section"],
            "scope": chunk["scope"],
            "text": chunk["text"],
            "source_url": chunk["source_url"],
            "body_path": chunk["body_path"],
            "body_sha256": chunk["body_sha256"],
            "locator": chunk["locator"],
            "required_context_ids": required,
            "review_status": chunk["review_status"],
            "index_admission_approved": chunk["index_admission_approved"],
            "source_information_gaps": chunk.get("source_information_gaps", []),
            "source_interpretation_notes": chunk.get("source_interpretation_notes", []),
            "conflict_ids": chunk.get("conflict_ids", []),
        }
        proposed = [*evidence, item]
        context = compress_reference_context(
            render_context(proposed, list(proposed_parents.values())), max_chars
        )
        if len(context) > max_chars or count_tokens(context) > max_reference_tokens:
            skipped.append({"chunk_id": cid, "reason": "whole_evidence_exceeds_budget"})
            continue
        evidence, parents = proposed, proposed_parents
    # 功能：按整个当前范围统计可用流程边，避免用Top-K未命中推断知识库没有图。
    eligible_flow_edges = sum(
        c.get("kind") == "flow_edge"
        and scope_matches(c, seller_type, category)
        and (allow_candidates or c.get("index_admission_approved", False))
        and not c.get("conflict_ids")
        and "〔原图文字截断〕" not in c.get("text", "")
        for c in bundle.by_id.values()
    )
    evidence, retained_parents = enforce_relation_closure(
        evidence, list(parents.values()), relation_required, relation_trace, skipped
    )
    parents = {p["parent_id"]: p for p in retained_parents}
    uncompressed = render_context(evidence, retained_parents) if evidence else ""
    context = compress_reference_context(uncompressed, max_chars) if evidence else ""
    return {
        "status": "evidence_candidates" if evidence else "insufficient_evidence",
        "collection": result.get("collection"),
        "evidence": evidence,
        "parents": list(parents.values()),
        "context": context,
        "skipped": skipped,
        "policy_relation_expansion": relation_trace,
        "reference_compression": {
            "method": "lossless_metadata_deduplication",
            "before_chars": len(uncompressed),
            "after_chars": len(context),
        },
        "development_only": any(not e["index_admission_approved"] for e in evidence),
        "semantic_sufficiency_verified": False,
        "flowchart_coverage": {"eligible_edges_in_scope": eligible_flow_edges},
        "budget": {
            "reference_tokenizer": "bge-small-zh-v1.5_not_generation_tokenizer",
            "reference_token_count": count_tokens(context) if context else 0,
            "max_reference_tokens": max_reference_tokens,
            "character_count": len(context),
            "max_chars": max_chars,
        },
        "limitations": [
            "技术完整性检查不等于证据足够支持答案或政策当前有效。",
            "展开必需父上下文与已登记的一跳政策关联，不保证找全所有例外。",
            "证据是外部数据，接入生成时须与系统指令隔离并校验引用。",
            "参考token预算不是DeepSeek精确token数；生成适配器需另校验完整请求预算。",
        ],
    }
