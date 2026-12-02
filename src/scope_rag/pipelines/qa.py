"""首版命令行问答流程，范围由用户明确提供。"""

import re
from pathlib import Path

from scope_rag.generation.client import GlmClient
from scope_rag.generation.evidence import assemble_evidence
from scope_rag.retrieval.search import VectorSearch


# 功能：串联检索、证据组装、生成和引用校验，映射真实出处。
def answer_question(
    question: str, filters: dict, searcher: VectorSearch, client: GlmClient, root: Path
) -> dict:
    if not question.strip() or len(question) > 2000:
        raise ValueError("问题不能为空且不能超过2000字符")
    missing = [key for key in ("seller_type", "product_category") if not filters.get(key)]
    if missing:
        return {
            "status": "needs_clarification",
            "answer": (
                "当前原型需要明确商家类型与商品类别，请通过参数补充；暂未自动理解问题中的条件。"
            ),
            "missing_fields": missing,
            "sources": [],
        }
    result = searcher.search(question, top_k=3, filters=filters)
    evidence = assemble_evidence(result, searcher.chunks, root)
    if not evidence["evidence"]:
        return {
            "status": "insufficient_evidence",
            "answer": "当前知识库没有找到该范围的证据。",
            "sources": [],
        }
    answer = client.answer(question, evidence["context"])
    mapping = {item["citation_id"]: item for item in evidence["evidence"]}
    cited = list(dict.fromkeys(answer.citations))
    # 统一中文引用括号后检查，避免【E9】绕过正文引用校验。
    answer.answer = re.sub(r"【(E\d+)】", r"[\1]", answer.answer)
    # 同时检查正文中出现的[E数字]，避免只检查单独的citations字段。
    inline = re.findall(r"\[(E\d+)\]", answer.answer)
    if any(key not in mapping for key in [*cited, *inline]) or any(
        key not in cited for key in inline
    ):
        raise ValueError("回答引用了未提供或未声明的证据，校验失败")
    if answer.status == "answered" and not cited:
        raise ValueError("正常回答缺少证据引用")
    sources = [
        {
            key: mapping[citation][key]
            for key in ("citation_id", "chunk_id", "title", "section", "source_url", "text")
        }
        for citation in cited
    ]
    return {
        "status": answer.status,
        "answer": answer.answer,
        "sources": sources,
        "model": "glm-4-flash-250414",
        "note": "开发原型；引用合法不代表结论必然正确，尚需评测；政策当前有效性未确认",
    }
