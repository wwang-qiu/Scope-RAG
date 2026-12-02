"""有限规则检查：条件与句内引用一致性，不冒充完整语义验证。"""

import re


# 功能：核对已知限定、确定性表达和句内触发条件，返回可用于一次修正的错误。
def answer_issues(answer, text, cited_evidence, parents):
    issues = []
    if answer.status == "answered" and re.search(
        r"(?:本轮|当前|所提供的)?证据(?:未|没有)(?:提供|包含|说明)[^。\n]{0,100}"
        r"(?:无法确认|不能确认)",
        text,
    ):
        issues.append(
            "回答承认缺少所需证据且无法确认，status不能为answered；保留已知事实并标记insufficient_evidence"
        )
    if (
        answer.status == "answered"
        and any(re.search(r"(?:详情页|详情页面).*?为准", e["text"]) for e in cited_evidence)
        and not re.search(r"(?:详情页|详情页面).*?为准", text)
    ):
        issues.append("回答遗漏引用条款中的商品详情页限定")
    if re.match(r"\s*(?:不是|不会|不需要)", text) and any(
        word in text for word in ("无法确认", "不能确认", "不能推断", "无法推断")
    ):
        issues.append("回答同时包含确定否定与无法确认，需要重新核对")
    # 功能：拦截已发现的过度解读；这是有限表达规则，不是通用法律/语义判定器。
    rejection = r"(?:不作|不按|不作为|不属于|不算|不构成)[^。；\n]{0,18}(?:描述不符|与描述不符)"
    support = "\n".join(e["text"] for e in cited_evidence)
    if not re.search(rejection, support):
        for sentence in re.split(r"[。；\n]", text):
            if re.search(rejection, sentence) and not any(
                word in sentence for word in ("不能据此", "无法据此", "不代表", "并不意味着")
            ):
                issues.append("政策解释超出直接证据：不能从厂家可能更改包装推导不按描述不符处理")
    # 功能：证据不足结论不引用普通条款；若混有已知事实，先拆句并仅给已知事实加引用。
    if answer.status == "insufficient_evidence":
        missing = r"未(?:提供|包含|涉及|说明|找到|给出)|没有(?:提供|明确|相关)|证据不足"
        for match in re.finditer(r"([^\[\]]+?)((?:\[E\d+\]\s*)+)", text):
            claim = match.group(1)
            sentence = re.split(r"[。！？\n]", claim.rstrip("。！？ \n"))[-1]
            if re.search(missing, sentence):
                issues.append(
                    "证据不足结论不应挂无关引用：将已知事实与无法确认分句，仅给直接支持的已知事实引用"
                )
    if answer.status != "answered":
        return issues
    evidence_map = {e["citation_id"]: e for e in cited_evidence}
    parent_map = {p["context_id"]: p["text"] for p in parents}
    # 只处理常见明确触发词；不根据词语重合宣称整句话语义正确。
    conditions = {
        "安装": r"安装后|已安装|安装过",
        "激活": r"激活后|已激活",
        "拆封": r"拆封后|已拆封",
        "使用": r"使用后|已使用",
    }
    for match in re.finditer(r"([^\[\]]+?)((?:\[E\d+\]\s*)+)", text):
        claim, citations = match.groups()
        if any(word in claim for word in ("无法确认", "不能确认", "未提及", "未说明")):
            continue
        ids = re.findall(r"E\d+", citations)
        sources = [evidence_map[cid] for cid in ids]
        support = "\n".join(
            e["text"]
            + "\n"
            + "\n".join(parent_map[pid] for pid in e.get("required_context_ids", []))
            for e in sources
        )
        for name, pattern in conditions.items():
            if re.search(pattern, claim) and name not in support:
                issues.append(
                    f"句内引用{','.join(ids)}没有包含“{name}”触发条件，"
                    "不能用该通用条款推导这个条件下的结论；删去无关补充，或引用直接支持条款"
                )
    return list(dict.fromkeys(issues))
