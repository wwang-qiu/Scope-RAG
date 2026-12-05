"""DeepSeek原生Function Calling适配，保留严格工具白名单和逐次调用统计。"""

import json

import httpx


# 功能：发送原生tools请求，拒绝截断、未知函数、非法参数封装和超预算调用列表。
def request_tool_calls(client, messages, definitions):
    if len(json.dumps(messages, ensure_ascii=False)) > 14000:
        raise ValueError("工具规划上下文超出字符预算")
    client.call_count += 1
    with httpx.Client(timeout=httpx.Timeout(30, connect=10), transport=client.transport) as http:
        response = http.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {client._api_key}"},
            json={
                "model": client.model,
                "messages": messages,
                "tools": definitions,
                "tool_choice": "auto",
                "thinking": {"type": "disabled"},
                "max_tokens": 512,
                "stream": False,
            },
        )
    if not response.is_success:
        raise ValueError(f"工具规划服务HTTP {response.status_code}")
    data = response.json()
    choice = data["choices"][0]
    if choice.get("finish_reason") not in {"tool_calls", "stop"}:
        raise ValueError("工具规划未完整结束")
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) > 4:
        raise ValueError("工具调用数量超出上限")
    if choice.get("finish_reason") == "tool_calls" and not calls:
        raise ValueError("工具规划缺少调用列表")
    allowed = {t["function"]["name"] for t in definitions}
    ids = set()
    for call in calls:
        if call.get("type") != "function" or call["function"]["name"] not in allowed:
            raise ValueError("模型请求未授权工具")
        if not isinstance(call.get("id"), str) or not call["id"] or call["id"] in ids:
            raise ValueError("工具调用编号非法或重复")
        ids.add(call["id"])
        arguments = json.loads(call["function"]["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须为对象")
    usage = data.get("usage") or {}
    client.usage_events.append(
        {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            if type(usage.get(k)) is int and usage[k] >= 0
        }
    )
    return {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
