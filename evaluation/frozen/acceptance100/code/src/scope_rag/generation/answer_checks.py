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
    # 已知周期条款的共享限定需覆盖代检与代修，不能只挂在最后一项后。
    if (
        answer.status == "answered"
        and "代检" in support
        and "代修" in support
        and "不含物流" in support
        and "代检" in text
        and "代修" in text
    ):
        shared = re.search(
            r"(?:均|都|两者|二者|上述周期|以上周期|这两个周期)[^。；\n]{0,16}不含物流",
            text,
        )
        parenthetical = re.search(r"[（(][^）)]{0,8}不含物流[^）)]{0,8}[）)]", text)
        if not shared and not parenthetical and text.count("不含物流") < 2:
            issues.append(
                "代检与代修共享不含物流时间的限定：明确写两者均不含物流时间，"
                "或分别说明，不能只把限定紧接在代修后"
            )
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
    # 同一条明确安装排除不能在回答包装问题时丢掉；不凭通用完好条件发明排除。
    if (
        "安装后非质量问题不支持退换货" in support
        and any(w in support for w in ("遥控器", "独立包装"))
        and any(w in text for w in ("遥控器", "独立包装"))
        and not re.search(r"安装[^。；\n]{0,20}非质量[^。；\n]{0,12}不支持", text)
    ):
        issues.append("同条包装说明还含安装后非质量问题排除，请独立保留，不承诺满足包装就一定可退")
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
        if re.search(r"(?:详情页|详情页面).*?为准", claim) and not re.search(
            r"(?:详情页|详情页面).*?为准", support
        ):
            issues.append("句内引用没有直接支持商品详情页限定，删除模板化补充或引用实际支持条款")
        if "不适用7天无理由" in support.replace(" ", "") and re.search(
            r"该结论需结合.*(?:完好|包装)", claim
        ):
            issues.append("具体排除独立适用，不把通用完好条件写成排除成立的前提")
        for name, pattern in conditions.items():
            if re.search(pattern, claim) and name not in support:
                issues.append(
                    f"句内引用{','.join(ids)}没有包含“{name}”触发条件，"
                    "不能用该通用条款推导这个条件下的结论；删去无关补充，或引用直接支持条款"
                )
    return list(dict.fromkeys(issues))
