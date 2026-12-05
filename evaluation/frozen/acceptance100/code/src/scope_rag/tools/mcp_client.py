"""MCP客户端使用真实子进程握手和工具调用，只允许启动固定项目服务。"""

import asyncio
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

from scope_rag.tools.registry import SCHEMAS


class McpToolBackend:
    # 功能：固定本地服务命令与超时，不接受模型传入命令、URL或环境变量。
    def __init__(self, timeout=20, url=None):
        self.timeout = timeout
        self.url = url or os.getenv("SCOPE_RAG_MCP_URL", "")
        if self.url:
            parsed = urlparse(self.url)
            if (
                parsed.username
                or parsed.password
                or not (
                    parsed.scheme == "https"
                    or (parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"})
                )
            ):
                raise ValueError("MCP只接受管理员配置的HTTPS或本机HTTP服务")

    # 功能：在受控子进程中初始化MCP，校验工具发现，执行并解析结构化结果。
    async def execute(self, name, arguments):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR"}
        }
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), PYTHONUTF8="1")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "scope_rag.tools.mcp_server"],
            env=env,
        )
        async with asyncio.timeout(self.timeout):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    if name not in {t.name for t in tools.tools}:
                        raise ValueError("MCP服务未暴露预期工具")
                    result = await session.call_tool(name, arguments)
                    if result.isError:
                        raise ValueError("MCP工具执行失败")
                    structured = getattr(result, "structuredContent", None)
                    if isinstance(structured, dict):
                        return structured
                    for item in result.content:
                        if getattr(item, "type", None) == "text":
                            value = json.loads(item.text)
                            if isinstance(value, dict):
                                return value
                    raise ValueError("MCP工具未返回结构化对象")

    # 功能：本地与MCP共用参数校验；协议失败显式上报，不静默伪装为本地成功。
    def call(self, name, arguments):
        if name not in SCHEMAS:
            raise ValueError("MCP工具未注册")
        checked = SCHEMAS[name][0].model_validate(arguments, strict=True).model_dump()
        return asyncio.run(
            self.execute_http(name, checked) if self.url else self.execute(name, checked)
        )

    # 功能：对管理员配置的远程或本机HTTP服务执行MCP握手，模型不能更改服务地址。
    async def execute_http(self, name, arguments):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        local = urlparse(self.url).hostname in {"127.0.0.1", "localhost"}
        async with (
            asyncio.timeout(self.timeout),
            httpx.AsyncClient(
                timeout=self.timeout,
                trust_env=not local,
                headers={"Accept": "application/json, text/event-stream"},
            ) as http,
        ):
            async with streamable_http_client(self.url, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    if name not in {t.name for t in tools.tools}:
                        raise ValueError("远程MCP缺少预期工具")
                    result = await session.call_tool(name, arguments)
                    if result.isError:
                        raise ValueError("远程MCP工具失败")
                    value = getattr(result, "structuredContent", None)
                    if not isinstance(value, dict):
                        for item in result.content:
                            if getattr(item, "type", None) == "text":
                                value = json.loads(item.text)
                                if isinstance(value, dict):
                                    break
                    if not isinstance(value, dict) or value.get("demo_only") is not True:
                        raise ValueError("远程MCP缺少预期模拟数据结构")
                    return value
