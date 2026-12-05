"""真实MCP双传输、持久记忆与压缩的本机验收，不调用收费大模型。"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import httpx

from scope_rag.context import ContextManager
from scope_rag.long_memory import LongTermMemory
from scope_rag.tools.mcp_client import McpToolBackend


# 功能：真实启动固定HTTP MCP服务，并核验stdio、HTTP、重启读取与预算压缩。
def main():
    root = Path(__file__).resolve().parents[1]
    stdio = McpToolBackend().call("get_demo_order", {"order_id": "DEMO-1001"})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR"}
    }
    env.update(PYTHONPATH=str(root / "src"), PYTHONUTF8="1")
    command = [sys.executable, "-m", "scope_rag.tools.mcp_server", "--http", "--port", str(port)]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags
    )
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        for _ in range(50):
            if proc.poll() is not None:
                raise RuntimeError("MCP HTTP服务提前退出")
            try:
                httpx.get(url, timeout=0.3, trust_env=False)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        remote = McpToolBackend(url=url).call("track_demo_order", {"order_id": "DEMO-1001"})
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    with tempfile.TemporaryDirectory() as tmp:
        path, sid, scope = (
            Path(tmp) / "memory.db",
            str(uuid4()),
            ("self_operated", "automotive", False),
        )
        LongTermMemory(path).remember(sid, scope, "轮胎安装后能退吗")
        restored, _ = LongTermMemory(path).recall(sid, scope, "那质量问题呢")
        LongTermMemory(path).forget(sid)
        deleted = not LongTermMemory(path).recall(sid, scope, "轮胎")[0]
    _, compression = ContextManager(300).prepare(
        "轮胎安装", ["轮胎安装后能退吗", *[f"历史问题{i}" * 30 for i in range(20)], "那质量问题呢"]
    )
    report = {
        "model_calls": 0,
        "stdio_initialized_and_called": stdio["status"] == "ok",
        "http_initialized_and_called": remote["status"] == "ok",
        "memory_restored_across_instances": bool(restored),
        "memory_deleted": deleted,
        "compression": compression,
        "limitations": [
            "真实本机MCP双传输；未连接第三方远程业务服务。",
            "未调用真实大模型，不代表生成质量验收。",
        ],
    }
    assert all(
        report[k]
        for k in (
            "stdio_initialized_and_called",
            "http_initialized_and_called",
            "memory_restored_across_instances",
            "memory_deleted",
        )
    )
    out = root / "evaluation/reports/extensions-smoke.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
