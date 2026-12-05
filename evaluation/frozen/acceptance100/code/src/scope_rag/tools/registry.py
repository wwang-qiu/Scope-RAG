"""同一工具Schema、参数校验与数据实现供本地Function Calling和MCP复用。"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: str = Field(pattern=r"^DEMO-[0-9]{4}$")


class RefundInput(OrderInput):
    fee_cents: int = Field(default=0, ge=0, le=10000000)


class ReturnDraftInput(OrderInput):
    reason: str = Field(min_length=1, max_length=200)


SCHEMAS = {
    "get_demo_order": (OrderInput, "读取模拟订单，编号必须由用户明确提供，不查询真实京东订单。"),
    "track_demo_order": (OrderInput, "读取模拟物流轨迹，不承诺真实送达时间。"),
    "preview_demo_refund": (
        RefundInput,
        "仅按模拟订单实付与用户指定扣费做金额试算，不判断退货资格。",
    ),
    "draft_demo_return": (ReturnDraftInput, "生成模拟退货草稿，未提交，不能退款或变更真实订单。"),
}


class ToolRegistry:
    # 功能：只加载项目内明确标注的模拟订单数据，不接受用户指定文件路径。
    def __init__(self, fixture=None):
        path = fixture or Path(__file__).with_name("demo_orders.json")
        payload = json.loads(path.read_text("utf-8"))
        self.orders = {o["order_id"]: o for o in payload["orders"]}

    # 功能：输出官方Function Calling格式的工具定义，Skill只选择其中已注册工具。
    def definitions(self, allowed=None):
        allowed = set(SCHEMAS) if allowed is None else set(allowed)
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema.model_json_schema(),
                },
            }
            for name, (schema, description) in SCHEMAS.items()
            if name in allowed
        ]

    # 功能：先校验白名单和严格参数，再执行模拟查询、试算或未提交草稿。
    def call(self, name, arguments):
        if name not in SCHEMAS:
            raise ValueError("工具未注册")
        args = SCHEMAS[name][0].model_validate(arguments, strict=True)
        order = self.orders.get(args.order_id)
        base = {"demo_only": True, "tool": name, "order_id": args.order_id}
        if order is None:
            return {**base, "status": "not_found", "message": "模拟数据中没有该订单"}
        if name == "get_demo_order":
            return {**base, "status": "ok", "order": order}
        if name == "track_demo_order":
            return {**base, "status": "ok", "events": order["tracking"]}
        if name == "preview_demo_refund":
            if args.fee_cents > order["paid_cents"]:
                raise ValueError("试算扣费不能高于模拟订单实付")
            return {
                **base,
                "status": "ok",
                "paid_cents": order["paid_cents"],
                "assumed_fee_cents": args.fee_cents,
                "preview_cents": order["paid_cents"] - args.fee_cents,
                "eligibility_verified": False,
                "submitted": False,
            }
        return {
            **base,
            "status": "draft",
            "reason": args.reason,
            "submitted": False,
            "message": "仅生成模拟草稿，未提交售后，未执行退款",
        }
