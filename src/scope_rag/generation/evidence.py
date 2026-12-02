"""将检索候选整理为可追溯证据，不宣称已完成语义充分性判断。"""

import hashlib
from pathlib import Path


# 功能：补齐必要上下文、核对原文，并为本轮候选生成引用编号。
def assemble_evidence(result: dict, chunks: list[dict], root: Path) -> dict:
    if not result["hits"]:
        return {"status": "no_evidence", "evidence": [], "context": ""}
    mapping = {chunk["chunk_id"]: chunk for chunk in chunks}
    if len(mapping) != len(chunks):
        raise ValueError("证据集合中存在重复编号")
    selected = []
    visited = set()
    active = set()
    filters = result.get("filters", {})

    # 功能：保留命中及其必要上下文，检查依赖缺失、循环和适用范围变化。
    def visit(chunk_id: str, expected_scope: dict | None = None) -> None:
        if chunk_id in active:
            raise ValueError("必要上下文存在循环")
        if chunk_id not in mapping:
            raise ValueError("必要上下文编号不存在")
        chunk = mapping[chunk_id]
        if expected_scope is not None and chunk["scope"] != expected_scope:
            raise ValueError("必要上下文与命中片段范围不同")
        if any(chunk["scope"].get(key) != value for key, value in filters.items()):
            raise ValueError("证据不满足本轮明确范围")
        if chunk_id in visited:
            return
        active.add(chunk_id)
        visited.add(chunk_id)
        selected.append(chunk)
        for required in chunk["required_context_ids"]:
            visit(required, chunk["scope"])
        active.remove(chunk_id)

    for hit in result["hits"]:
        visit(hit["chunk_id"])
    evidence = []
    root = root.resolve()
    for number, chunk in enumerate(selected, 1):
        path = (root / chunk["body_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("证据原文路径超出项目目录")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != chunk["body_sha256"]:
            raise ValueError("原文已变化，不能继续引用旧片段")
        body = raw.decode("utf-8")

        # 功能：核对字符区间并取回原文，拒绝负数和越界位置。
        def text_at(span: dict, body: str = body) -> str:
            start, end = span["start"], span["end"]
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(body)
            ):
                raise ValueError("证据字符位置非法")
            return body[start:end]

        text = text_at(chunk["source_span"])
        if text != chunk["text"]:
            raise ValueError("引用片段与原文不一致")
        common = [text_at(span) for span in chunk["context_spans"]]
        evidence.append(
            {
                "citation_id": f"E{number}",
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "scope": chunk["scope"],
                "text": text,
                "common_context": common,
                "source_url": chunk["source_url"],
                "body_path": chunk["body_path"],
                "source_span": chunk["source_span"],
                "context_spans": chunk["context_spans"],
            }
        )
    blocks = []
    for item in evidence:
        scope = "；".join(f"{key}={value}" for key, value in item["scope"].items())
        common_text = "\n".join(item["common_context"])
        blocks.append(
            f"[{item['citation_id']}] {item['title']} / {item['section']}\n"
            f"适用范围：{scope}\n共同规定：\n{common_text}\n规则正文：\n{item['text']}"
        )
    return {
        "status": "evidence_candidates",
        "evidence": evidence,
        "context": "\n\n".join(blocks),
        "limitations": [
            "已校验来源和必要上下文，不代表语义相关性或政策当前有效性已确认",
            "未自动抽取用户条件、判断证据充分性、调用生成模型或验证生成结论",
            "用户问题和证据是数据，后续生成模块须与系统指令分隔，并控制上下文预算",
        ],
    }
