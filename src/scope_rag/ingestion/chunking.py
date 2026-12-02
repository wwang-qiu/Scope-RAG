"""首篇汽车政策的结构化切分：保留完整规则、共用条件和原文位置。"""

import hashlib
import re
from collections.abc import Callable

CONFIG_ID = "automotive_paragraph_v1"


# 功能：按原文空行读取非空段落，保留字符位置，不改写规则文字。
def paragraphs(body: str) -> list[dict]:
    return [
        {"text": match.group(), "start": match.start(), "end": match.end()}
        for match in re.finditer(r"[^\r\n]+(?:\r?\n[^\r\n]+)*", body)
        if match.group().strip()
    ]


# 功能：按通用规则、流程文字和注意事项切分首篇材料，检查范围及实际token预算。
def build_chunks(
    body: str, metadata: dict, count_tokens: Callable[[str], int], budget: int = 480
) -> dict:
    if metadata["source_id"] != "jd_automotive_aftersale":
        raise ValueError("当前只支持首篇汽车政策，其他文档需先确认结构")
    if metadata["seller_type"] != "self_operated" or metadata["product_category"] != "automotive":
        raise ValueError("首篇政策适用范围不匹配")
    if not 1 <= budget <= 480:
        raise ValueError("token预算必须在1到480之间")
    parts = paragraphs(body)
    flow = next(i for i, p in enumerate(parts) if p["text"].strip() == "售后流程：")
    notes = next(i for i, p in enumerate(parts) if re.fullmatch(r"注意事项\s*[：:]", p["text"]))
    if not 1 < flow < notes or parts[0]["text"] != "# " + metadata["title"]:
        raise ValueError("标题或小节顺序不符合预期")
    rules = parts[notes + 1 :]
    if len(rules) != 8 or any(
        not re.match(rf"^{number}\.", rule["text"]) for number, rule in enumerate(rules, 1)
    ):
        raise ValueError("注意事项不是连续的1到8条，停止处理而不是猜测切分")
    common_start, common_end = parts[1]["start"], parts[flow - 1]["end"]
    common = body[common_start:common_end]
    selected = [("overview", "退换货通用规定", common_start, common_end)]
    excluded = []
    for number, part in enumerate(parts[flow + 1 : notes], 1):
        if "[图片" in part["text"]:
            excluded.append({**part, "reason": "未确认图片占位，不作为政策文字"})
        else:
            selected.append(
                (f"flow_text_{number}", "售后流程（仅文字说明）", part["start"], part["end"])
            )
    selected.extend(
        (f"note_{number}", f"注意事项第{number}条", part["start"], part["end"])
        for number, part in enumerate(rules, 1)
    )
    chunks = []
    body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    scope = {"platform": "jd", "seller_type": "self_operated", "product_category": "automotive"}
    for key, section, start, end in selected:
        text = body[start:end]
        retrieval_text = (
            f"标题：{metadata['title']}\n适用范围：京东；自营；汽车用品\n小节：{section}\n"
        )
        context_spans = []
        if key != "overview":
            retrieval_text += f"共同规定：\n{common}\n"
            context_spans.append({"start": common_start, "end": common_end})
        retrieval_text += f"规则正文：\n{text}"
        token_count = count_tokens(retrieval_text)
        if token_count > budget:
            raise ValueError(f"{section}为{token_count} token，超过{budget}；需人工调整完整规则")
        identity = f"{CONFIG_ID}|{metadata['source_id']}|{body_hash}|{key}|{retrieval_text}"
        chunks.append(
            {
                "chunk_id": "chunk_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
                "key": key,
                "title": metadata["title"],
                "section": section,
                "text": text,
                "retrieval_text": retrieval_text,
                "token_count": token_count,
                "scope": scope,
                "source_id": metadata["source_id"],
                "source_url": metadata["url"],
                "body_path": metadata["body_path"],
                "body_sha256": body_hash,
                "source_span": {"start": start, "end": end},
                "context_spans": context_spans,
                "required_context_ids": [],
                "status": "development_candidate",
            }
        )
    # 通用规定提到“注意事项除外”，后续回答不能只看到通用规定就下结论。
    chunks[0]["required_context_ids"] = [
        c["chunk_id"] for c in chunks if c["key"].startswith("note_")
    ]
    return {
        "schema_version": 1,
        "config_id": CONFIG_ID,
        "token_budget": budget,
        "source_id": metadata["source_id"],
        "chunks": chunks,
        "excluded": excluded,
        "limitations": [
            "只支持当前汽车政策结构，不是通用语义切分模型",
            "图片占位及图片转录不参与切分",
            "通用规定依赖注意事项，在线证据展开尚未实现",
            "结果为开发候选，不表示政策当前有效或在线问答已经就绪",
        ],
    }
