"""证据到生成的边界：澄清、空证据阻断、开发隔离和引用一致性。"""

import json
import re

from scope_rag.context import expand_reference_context
from scope_rag.generation.answer_checks import answer_issues
from scope_rag.generation.deepseek import AnswerSchemaError
from scope_rag.generation.evidence import render_context
from scope_rag.pipelines.request_plan import OrderFacts


# 功能：只在显式询问流程图且整个范围无可用流程边时跳过模型，不把召回失败当作无资料。
def flowchart_unavailable(question, package):
    return (
        "流程图" in question
        and package.get("flowchart_coverage", {}).get("eligible_edges_in_scope") == 0
    )


# 功能：只把已组装证据交给生成适配器，校验引用并从可信证据映射来源。
def answer_from_evidence(
    question, package, client=None, *, allow_candidates=False, require_insufficient=False
):
    if not question.strip() or len(question) > 2000:
        raise ValueError("问题不能为空且不能超过2000字符")
    if package["status"] == "needs_clarification":
        return {
            "status": "needs_clarification",
            "answer": "请补充明确的商家类型、商品类别或适用条件。",
            "missing_fields": package.get("missing_fields", []),
            "sources": [],
        }
    if flowchart_unavailable(question, package):
        return {
            "status": "insufficient_evidence",
            "answer": "当前检索范围内未提供可用的相关流程图，无法确认其中的步骤；"
            "不能据此判断官方原图是否展示了该步骤。",
            "sources": [],
            "reason": "flowchart_unavailable_in_scope",
            "generation_calls": 0,
            "collection": package.get("collection"),
        }
    if not package.get("evidence"):
        return {
            "status": "insufficient_evidence",
            "answer": "当前范围内没有可用于回答的合格证据。",
            "sources": [],
            "skipped": package.get("skipped", []),
        }
    evidence, parents = package["evidence"], package["parents"]
    actual = expand_reference_context(package["context"])
    case_facts = actual.pop("case_facts", [])
    expected_facts = package.get("case_facts", [])
    if case_facts != expected_facts:
        raise ValueError("业务事实与证据包映射不一致")
    for facts in case_facts:
        checked = OrderFacts.model_validate(facts, strict=True)
        if any(
            e["scope"].get("seller_type") != checked.seller_type
            or e["scope"].get("product_category") not in {None, checked.category}
            for e in evidence
        ):
            raise ValueError("业务事实与政策证据范围不一致")
    if actual != json.loads(render_context(evidence, parents)):
        raise ValueError("证据正文与证据包映射不一致")
    mapping = {e["citation_id"]: e for e in evidence}
    if len(mapping) != len(evidence):
        raise ValueError("证据引用编号重复")
    parent_ids = {p["context_id"] for p in parents}
    for item in evidence:
        if not item["index_admission_approved"] and not allow_candidates:
            raise ValueError("待审核证据仅允许显式开发验证")
        if item.get("conflict_ids") or "〔原图文字截断〕" in item["text"]:
            raise ValueError("证据存在未解决冲突或截断")
        if set(item["required_context_ids"]) - parent_ids:
            raise ValueError("生成前缺少必需父上下文")
    if client is None:
        raise ValueError("请在本机配置DeepSeek API Key后再调用生成")
    if require_insufficient and hasattr(client, "evidence_incomplete"):
        client.evidence_incomplete = True
    usages = []
    revision_count = 0
    try:
        answer = client.answer(question, package["context"])
    except AnswerSchemaError as exc:
        if not callable(getattr(type(client), "repair_schema", None)):
            raise
        usages.append(dict(getattr(client, "last_usage", {})))
        revision_count = 1
        answer = client.repair_schema(question, package["context"], exc)
    usages.append(dict(getattr(client, "last_usage", {})))
    # 结构修正和语义/引用修正共用一次预算，结构修好后不得再开第二次修正。
    for attempt in range(revision_count, 2):
        text = re.sub(r"【([EP]\d+)】", r"[\1]", answer.answer)
        inline = re.findall(r"\[([EP]\d+)\]", text)
        citations = list(dict.fromkeys(answer.citations))
        issues = []
        if require_insufficient and answer.status == "answered":
            issues.append(
                "多轮检索证据未确认充足，必须说明缺口并返回insufficient_evidence或needs_clarification"
            )
        if any(cid not in mapping for cid in [*inline, *citations]) or set(inline) != set(
            citations
        ):
            issues.append("回答引用了不存在、未声明或正文未使用的证据；只能使用原证据中的E编号")
        if answer.status == "answered" and not citations:
            issues.append("正常回答必须在正文中引用支持证据")
        cited_evidence = [mapping[cid] for cid in citations if cid in mapping]
        if not issues:
            issues = answer_issues(answer, text, cited_evidence, parents)
        if not issues:
            break
        if attempt or not callable(getattr(type(client), "revise", None)):
            if isinstance(getattr(client, "last_diagnostics", None), dict):
                # 仅记录程序生成的检查原因，不保存用户问题或无效模型原文。
                client.last_diagnostics["validation_checks_failed"] = issues
            raise ValueError("；".join(issues))
        answer = client.revise(question, package["context"], answer, issues)
        usages.append(dict(getattr(client, "last_usage", {})))
        revision_count = 1
    usage = dict(usages[-1])
    if revision_count:
        usage = {
            key: sum(u.get(key, 0) for u in usages)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
    required = {pid for e in cited_evidence for pid in e["required_context_ids"]}
    return {
        "status": answer.status,
        "answer": text,
        "sources": cited_evidence,
        "required_parent_contexts": [p for p in parents if p["context_id"] in required],
        "model": client.model,
        "usage": usage,
        "generation_calls": 1 + revision_count,
        "revision_count": revision_count,
        "collection": package.get("collection"),
        "development_only": any(not e["index_admission_approved"] for e in evidence),
        "checks": {
            "citation_ids_and_inline_consistency": "passed",
            "claim_support": "not_automatically_verified",
            "limited_condition_and_qualifier_checks": "passed",
            "scope_and_condition_faithfulness": "requires_review",
        },
        "note": "引用编号一致不代表结论已被语义验证；开发候选及政策有效性仍需审核。",
    }
