"""按问题复杂度选择直接交流、单轮或多轮检索；改编依据见第三方许可说明。"""

import re
from dataclasses import dataclass

_MULTI_HOP_CUES = ("同时", "并且", "还是", "如果", "但是已经", "过了", "既", "又")
_MULTI_ASPECTS = ("哪些条件", "哪些材料", "办理退换修", "分别", "区别", "比较", "以及")
_SOCIAL = {
    "嗨": "你好，请描述需要咨询的售后问题。",
    "感谢": "不客气，有其他售后问题可以继续问。",
    "再见": "再见。",
    "早上好": "早上好，请描述需要咨询的售后问题。",
    "辛苦了": "不客气，有其他售后问题可以继续问。",
    "你好": "你好，我是Scope-RAG。你可以选择商家和品类，咨询售后政策。",
    "您好": "你好，我可以依据本地政策资料回答售后问题，并提供原文引用。",
    "hi": "你好，请描述你想咨询的售后问题。",
    "hello": "你好，请描述你想咨询的售后问题。",
    "谢谢": "不客气。你可以继续追问；政策结论仍会重新检索依据。",
    "谢谢你": "不客气，有其他售后政策问题可以继续问。",
    "你是谁": "我是Scope-RAG，电商售后政策问答助手，可检索政策并展示引用。",
    "你能做什么": "我可以查询当前知识库覆盖的售后政策；不查询真实订单或执行退款。",
}


@dataclass(frozen=True)
class Route:
    strategy: str
    reason: str
    direct_answer: str = ""


# 功能：精确白名单允许不检索的普通交流，政策问题永远不能绕过检索。
def rule_based_complexity(query, requested="auto"):
    text = query.strip()
    normalized = re.sub(r"[！!？?。,.，\s]", "", text).lower()
    if normalized in _SOCIAL:
        return Route("direct", "social_whitelist", _SOCIAL[normalized])
    if requested in {"single", "multi"}:
        return Route(requested, "explicit_strategy")
    if any(cue in text for cue in _MULTI_ASPECTS) or (
        len(text) > 18 and any(cue in text for cue in _MULTI_HOP_CUES)
    ):
        return Route("multi", "multi_constraint_query")
    return Route("single", "single_policy_or_faq")


# 功能：仅在可能省略对象或使用代词时启用会话消歧；问候不调用模型。
def needs_resolution(question, history):
    if not history or rule_based_complexity(question).strategy == "direct":
        return False
    return question.startswith(("那", "这个", "这种", "它", "上面", "刚才", "如果", "还需要")) or (
        len(question) < 24
        and not any(
            word in question for word in ("轮胎", "电脑", "手机", "家居", "软件", "京东", "第三方")
        )
    )
