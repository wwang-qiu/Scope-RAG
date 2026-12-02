"""按当前不可变快照生成V1范围与隔离清单，不变更审核或索引。"""

import json
from collections import Counter
from pathlib import Path

from scope_rag.retrieval.milvus_store import PolicyBundle
from scope_rag.retrieval.scope_rules import scope_matches

GROUPS = {
    "refund_conflict": (
        "退款版本冲突",
        "V1隔离；先核实当前版本和适用商家，不按页面顺序选一个答案。",
    ),
    "mixed_seller": (
        "商家范围需按条款拆分",
        "V1隔离；先区分自营、第三方及通用操作，不能把mixed直接视作全部商家。",
    ),
    "service_badge": (
        "服务权益条件待接入",
        "V1隔离；补充30天/90天服务标识、起算点及审核条件后独立验收。",
    ),
    "general_scope": (
        "通用政策范围待细化",
        "V1暂不扩展；逐条核对品类例外、商家、责任、包邮、会员等条件，再显式登记适用范围。",
    ),
    "truncated_text": (
        "原图文字截断",
        "只隔离涉及截断文字的知识块，保留同一来源其他完整条款；不补造缺字。",
    ),
}


# 功能：使用互斥主原因统计，避免多重拒绝原因被重复加总。
def group_for(chunk):
    reasons = set(chunk["admission_reasons"])
    if "unresolved_policy_conflict" in reasons:
        return "refund_conflict"
    if "incomplete_source_text" in reasons:
        return "truncated_text"
    if "seller_scope_unresolved" in reasons:
        return "mixed_seller"
    if chunk["scope"].get("required_service_badges"):
        return "service_badge"
    if reasons == {"category_scope_unresolved"}:
        return "general_scope"
    raise ValueError("发现未归类隔离原因：" + ",".join(sorted(reasons)))


# 功能：校验完整快照后输出来源级与逐块范围报告，并生成可交付的V1范围文档。
def main():
    root = Path(__file__).resolve().parents[1]
    bundle = PolicyBundle(root, root / "data/vectors/policies_v2")
    chunks = bundle.chunks
    approved = [c for c in chunks if c["index_admission_approved"]]
    quarantined = [c for c in chunks if not c["index_admission_approved"]]
    rows = []
    for c in quarantined:
        group = group_for(c)
        rows.append(
            {
                "chunk_id": c["chunk_id"],
                "source_id": c["source_id"],
                "section": c["section"],
                "text": c["text"],
                "locator": c["locator"],
                "reasons": c["admission_reasons"],
                "group": group,
                "decision": GROUPS[group][1],
            }
        )
    counts = Counter(r["group"] for r in rows)
    assert sum(counts.values()) == len(quarantined)
    assert len({r["chunk_id"] for r in rows}) == len(rows)
    sources = []
    for sid in dict.fromkeys(c["source_id"] for c in chunks):
        source_chunks = [c for c in chunks if c["source_id"] == sid]
        source_approved = sum(c["index_admission_approved"] for c in source_chunks)
        sources.append(
            {
                "source_id": sid,
                "title": source_chunks[0]["title"],
                "total": len(source_chunks),
                "admitted": source_approved,
                "quarantined": len(source_chunks) - source_approved,
            }
        )
    categories = ["automotive", "computer", "mobile_digital", "home_furniture", "software_office"]
    coverage = [
        {
            "seller_type": seller,
            "category": category,
            "eligible_chunks": sum(scope_matches(c, seller, category) for c in approved),
        }
        for seller in ("self_operated", "third_party")
        for category in categories
    ]
    report = {
        "scope_decision": "v1_uses_current_admitted_snapshot_only",
        "collection": bundle.collection,
        "snapshot_sha256": bundle.digest,
        "total_chunks": len(chunks),
        "admitted_chunks": len(approved),
        "quarantined_chunks": len(quarantined),
        "sources": sources,
        "groups": {
            key: {"title": title, "count": counts[key], "decision": decision}
            for key, (title, decision) in GROUPS.items()
        },
        "reason_counts_overlapping": dict(
            Counter(reason for c in quarantined for reason in c["admission_reasons"])
        ),
        "coverage": coverage,
        "quarantined_items": rows,
        "policy_effectiveness_verified": False,
        "index_changed": False,
        "note": "191/213等数字由当前快照计算；来源准入数不等于该主题全部问题都能回答。",
    }
    output = root / "evaluation/reports/v1-scope-audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# V1支持范围与隔离处理清单",
        "",
        "依据当前快照自动核对，决策为：V1只使用已经满足准入条件的本地政策条款。",
        "范围核对不放宽现有准入，不修改原文，也不意味着政策当前有效性已经确认。",
        "",
        f"当前共{len(sources)}个来源、{len(chunks)}个知识块；{len(approved)}个可默认检索，"
        f"{len(quarantined)}个继续隔离。",
        "",
        "## V1可演示内容",
        "",
        "- 自营汽车用品、电脑、手机数码、家具厨具家装：已保留的退换修条件及完整条款。",
        "- 第三方商家：七天无理由退货通用规则、适用分类与详情页限定。",
        "- 第三方软件电脑办公：该来源中的特定售后条款，页面使用“软件/电脑办公（三方）”品类。",
        "- 已保留且内容完整的流程关系；电脑自营图片1已删除，相关流程图问题返回证据不足。",
        "- 所有回答都要求范围匹配及证据支持；有准入来源不等于保证每个问题有答案。",
        "",
        "## V1不承诺的能力",
        "",
        "- 银行退款到账时限、存在版本冲突的退款条款。",
        "- 30天质保、90天只换不修等依赖服务标识的权益判断。",
        "- PLUS身份、责任原因、包邮及取件方式共同决定的完整运费核算。",
        "- 混合商家来源未拆清的条款，以及文字截断、已删除图中的步骤。",
        "- 实际订单查询或提交售后、多轮语义记忆、自动判定政策实时有效性。",
        "",
        "## 隔离项的处理顺序",
        "",
        "下面采用互斥主原因统计；同一知识块可能有多个拒绝原因，不能直接把原因计数相加。",
        "",
        "| 主原因 | 块数 | V1决定及后续处理 |",
        "| --- | ---: | --- |",
    ]
    for key, (title, decision) in GROUPS.items():
        lines.append(f"| {title} | {counts[key]} | {decision} |")
    lines += [
        "",
        "V1交付前必须做的是明确支持范围和验证隔离，而不是把全部隔离项都放开。",
        "后续扩展优先核对通用售后操作与范围规则，再接服务权益条件；退款冲突先确认版本，截断内容独立校订。",
        "",
        "## 按来源统计",
        "",
        "| 来源 | 总块数 | 可检索 | 隔离 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for source in sources:
        lines.append(
            f"| {source['title']} | {source['total']} | "
            f"{source['admitted']} | {source['quarantined']} |"
        )
    lines += [
        "",
        "## 验收与追溯",
        "",
        "- 默认关闭“使用待审核材料”，测试正常回答、证据不足和删除图后的行为。",
        "- 选择的商家/品类与问题冲突时，当前仍需用户更正选择；自动识别与澄清不是已完成能力。",
        "- 完整213条逐块清单、原文位置、全部拒绝原因和处理决定见本地 "
        "`evaluation/reports/v1-scope-audit.json`。",
        "- `python scripts/audit_v1_scope.py` 可重新生成，报告绑定当前快照哈希。",
        "- 此文档是当前版本范围说明，不是完整电商政策覆盖或生产上线承诺。",
        "",
    ]
    (root / "docs/v1-supported-scope.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "admitted": len(approved),
                "quarantined": len(quarantined),
                "groups": dict(counts),
                "snapshot": bundle.collection,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
