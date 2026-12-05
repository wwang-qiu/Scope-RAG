"""仅暴露模拟业务工具的真实MCP stdio服务，stdout保留给协议通信。"""

import argparse

from mcp.server.fastmcp import FastMCP

from scope_rag.tools.registry import ToolRegistry

mcp = FastMCP("scope-rag-demo-tools")
registry = ToolRegistry()


# 功能：通过MCP读取模拟订单，参数仍由共享注册表校验。
@mcp.tool()
def get_demo_order(order_id: str) -> dict:
    return registry.call("get_demo_order", {"order_id": order_id})


# 功能：通过MCP读取模拟物流记录，不访问外部订单服务。
@mcp.tool()
def track_demo_order(order_id: str) -> dict:
    return registry.call("track_demo_order", {"order_id": order_id})


# 功能：通过MCP计算明确假设下的模拟退款金额。
@mcp.tool()
def preview_demo_refund(order_id: str, fee_cents: int = 0) -> dict:
    return registry.call("preview_demo_refund", {"order_id": order_id, "fee_cents": fee_cents})


# 功能：通过MCP返回未提交的模拟售后草稿。
@mcp.tool()
def draft_demo_return(order_id: str, reason: str) -> dict:
    return registry.call("draft_demo_return", {"order_id": order_id, "reason": reason})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()
    mcp.settings.host = "127.0.0.1"
    mcp.settings.port = args.port
    mcp.run(transport="streamable-http" if args.http else "stdio")
