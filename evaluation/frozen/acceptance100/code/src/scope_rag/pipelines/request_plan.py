"""在工具和政策分流前统一订单指代、任务需求及已核验业务事实。"""

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OrderFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: str = Field(pattern=r"^DEMO-[0-9]{4}$")
    demo_only: Literal[True] = True
    source: Literal["validated_demo_order"] = "validated_demo_order"
    product: str = Field(min_length=1, max_length=80)
    seller_type: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    installed: bool
    state: str = Field(min_length=1, max_length=40)


@dataclass
class RequestPlan:
    original_question: str
    effective_question: str
    order_ids: list[str] = field(default_factory=list)
    tool_tasks: list[str] = field(default_factory=list)
    needs_policy: bool = False
    memory_used: bool = False
    clarification: str = ""
    policy_question: str = ""


# 功能：只识别明确模拟订单编号，统一大小写，避免模型创造或选择用户没给出的订单。
def order_ids(text):
    return list(dict.fromkeys(re.findall(r"(?<![A-Za-z0-9])DEMO-[0-9]{4}(?![0-9])", text.upper())))


# 功能：把已分派给工具的业务查询从政策子问题中分离，保留用户条件和订单指代。
def policy_subquestion(question, ids, tool_tasks):
    if not tool_tasks:
        return question
    separated = re.sub(
        r"(?:并且|并|同时|顺便|然后|再)(?=(?:帮我)?(?:判断|说明|看看|确认|解释|是否|能|可|支持))",
        "，",
        question,
    )
    parts = re.split(r"[，,；;。\n]", separated)
    kept = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        policy = bool(re.search(r"政策|规则|条件|无理由|质量|能.*退|能.*换|是否|支持|可以", part))
        business = bool(re.search(r"物流|运单|到哪|跟踪|查.*订单|试算|草稿", part))
        if not business or policy:
            kept.append(part)
    text = "；".join(kept) or "请说明所问商品的退换货政策及适用条件"
    if ids and not order_ids(text):
        text = "模拟订单" + "、".join(ids) + "：" + text
    return text


# 功能：先判断任务与指代，再生成统一计划；历史中多个订单或更换对象时先追问。
def plan_request(question, history=()):
    explicit = order_ids(question)
    tracking = bool(
        re.search(
            r"物流|运单|跟踪|快递.*(?:哪|进度|状态)|"
            r"包裹.*(?:哪|位置)|运输.*(?:哪|什么地方)|配送进度|到哪|送到哪|发货(?:了)?[吗没]",
            question,
        )
    )
    tracking = tracking and not bool(
        re.search(
            r"物流(?:费|费用)|运费|物流时间.*(?:算|含)|(?:检测|维修|代检|代修).*物流", question
        )
    )
    preview = bool(
        re.search(r"试算|退款金额|能退多少钱|退费.*多少钱|算算.*退回|退款.*预估|应退金额", question)
    )
    draft = bool(re.search(r"(?:退货|售后).*草稿|(?:帮我|替我)(?:申请|办理)?退货", question))
    policy = bool(
        re.search(
            r"(?:能不能|能否|可以|可不可以|能).{0,4}(?:退|换)|是否.*(?:退|换|售后)|"
            r"支持.*(?:退|换|售后)|(?:退|换)货条件|政策|规则|无理由|质量问题|售后条件",
            question,
        )
    )
    if preview and not any(w in question for w in ("规则", "政策", "资格", "条件")):
        policy = False
    if draft and not any(w in question for w in ("是否", "能不能", "能否", "政策", "条件")):
        policy = False
    if re.match(r"^(那|这个|这单|它|该订单|刚才|上面)", question) and any(
        word in question for word in ("质量", "退货", "退换", "售后")
    ):
        policy = True
    tasks = []
    if tracking:
        tasks.append("track_demo_order")
    if preview:
        tasks.append("preview_demo_refund")
    if draft:
        tasks.append("draft_demo_return")
    # 一般政策的运输时效问题不强制索要订单，保留原RAG行为。
    generic_policy = (
        policy and not explicit and not re.match(r"^(那|这个|这单|它|该订单|刚才|上面)", question)
    )
    if generic_policy and not any(w in question for w in ("查", "跟踪", "试算", "草稿")):
        tasks = []
    if "查订单" in question and not tasks:
        tasks.append("get_demo_order")
    followup = bool(re.match(r"^(那|这个|这单|它|该订单|刚才|上面|再查)", question))
    ids, inherited = explicit, False
    clarification = ""
    if not ids and (tasks or (policy and followup)) and not generic_policy:
        if any(word in question for word in ("另一个", "其他订单", "新订单", "换个")):
            clarification = "请提供新订单的模拟编号，不能沿用上一笔订单。"
        else:
            for turn in reversed(history):
                candidates = order_ids(turn)
                if candidates:
                    if len(candidates) == 1:
                        ids, inherited = candidates, True
                    else:
                        clarification = "历史涉及多个模拟订单，请明确本次指的是哪一笔。"
                    break
    if not ids and tasks and not clarification:
        clarification = "业务工具仅支持模拟数据，请提供DEMO-1001或DEMO-1002。不要输入真实订单。"
    if len(ids) > 2:
        clarification = "一次最多处理两笔模拟订单，请缩小范围。"
    if explicit and not tasks and not policy:
        tasks = ["get_demo_order"]
    effective = question
    if inherited:
        effective += "（当前会话订单：" + "、".join(ids) + "）"
    if len(effective) > 2000:
        clarification = "补全订单后的问题超过长度限制，请简化问题。"
    return RequestPlan(
        question,
        effective,
        ids,
        tasks,
        policy or not tasks,
        inherited,
        clarification,
        policy_subquestion(effective, ids, tasks) if policy or not tasks else "",
    )


# 功能：从已核验模拟目录构建受限业务事实；来源和政策证据保持分开。
def validated_order_facts(order, seller_type, category):
    if order["seller_type"] != seller_type or order["category"] != category:
        raise ValueError("订单事实超出用户选择的范围")
    return OrderFacts.model_validate(
        {
            **{
                k: order[k]
                for k in ("order_id", "product", "seller_type", "category", "installed", "state")
            },
            "demo_only": True,
            "source": "validated_demo_order",
        },
        strict=True,
    ).model_dump()


# 功能：业务事实仅补充检索条件，不产生政策承诺或修改用户明确选择的范围。
def grounded_query(question, facts):
    if not facts:
        return question
    details = "；".join(
        f"商品：{f['product']}；安装状态：{'已安装' if f['installed'] else '未安装'}" for f in facts
    )
    return question + "\n已核验的模拟订单事实：" + details
