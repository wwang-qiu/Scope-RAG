"""本地快照准入：用户审核确认与文件版本绑定，不代表政策实时有效。"""

import hashlib
import json

from scope_rag.retrieval.scope_rules import GENERAL_CATEGORY_SOURCES

REVIEW_PATH = "evaluation/reports/manual-review-confirmation.json"


# 功能：核对用户确认和当前材料清单，材料版本变化时停止准入更新。
def load_review(root, materials_raw):
    path = root / REVIEW_PATH
    if not path.exists():
        return set(), None
    raw = path.read_bytes()
    record = json.loads(raw)
    if record.get("status") != "user_reported_manual_review_completed":
        raise ValueError("人工审核确认状态不支持准入")
    if record.get("materials_manifest_sha256") != hashlib.sha256(materials_raw).hexdigest():
        raise ValueError("材料版本已变化，需重新确认人工审核")
    current = {d["source_id"]: d for d in json.loads(materials_raw)["documents"]}
    reviewed = set()
    for document in record["documents"]:
        sid = document["source_id"]
        if sid in reviewed or sid not in current:
            raise ValueError("审核来源重复或不在当前清单")
        for kind in ("body", "structure", "parse"):
            name, sha = kind + "_path", kind + "_sha256"
            if any(document[k] != current[sid][k] for k in (name, sha)):
                raise ValueError("审核文件记录与当前清单不符")
            target = (root / document[name]).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError("审核文件路径越界")
            if hashlib.sha256(target.read_bytes()).hexdigest() != document[sha]:
                raise ValueError("人工审核后的文件已发生变化")
        reviewed.add(sid)
    return reviewed, hashlib.sha256(raw).hexdigest()


# 功能：对每个知识块独立检查审核、范围、冲突和依赖正文，保留拒绝原因。
def apply_admission(chunks, parents, reviewed):
    parent_map = {p["parent_id"]: p for p in parents}
    for chunk in chunks:
        reasons = []
        if chunk["source_id"] not in reviewed:
            reasons.append("manual_review_missing")
        scope = chunk["scope"]
        seller = scope.get("seller_type")
        if seller not in {"self_operated", "third_party"}:
            reasons.append("seller_scope_unresolved")
        if not scope.get("product_category") and not (
            scope.get("product_category") is None
            and GENERAL_CATEGORY_SOURCES.get(chunk["source_id"]) == seller
        ):
            reasons.append("category_scope_unresolved")
        if chunk.get("conflict_ids"):
            reasons.append("unresolved_policy_conflict")
        required = chunk.get("required_parent_ids", [])
        dependencies = [parent_map.get(pid) for pid in required]
        if any(p is None or p.get("source_id") != chunk["source_id"] for p in dependencies):
            reasons.append("invalid_parent_dependency")
        if "〔原图文字截断〕" in chunk["text"] or any(
            p and "〔原图文字截断〕" in p["text"] for p in dependencies
        ):
            reasons.append("incomplete_source_text")
        chunk["index_admission_approved"] = not reasons
        chunk["admission_reasons"] = reasons
        chunk["admission_scope"] = "reviewed_local_snapshot_not_live_policy"
        if chunk["source_id"] in reviewed:
            chunk["review_status"] = "user_reviewed_current_snapshot"
        chunk["status"] = "reviewed_local_snapshot" if not reasons else "quarantined"
