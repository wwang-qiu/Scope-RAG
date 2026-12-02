"""测试智谱免费模型连接；只发送固定问候，不接入政策问答。"""

import argparse
import getpass
import json
import os

import httpx

ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
MODEL = "glm-4.7-flash"
FREE_MODELS = (MODEL, "glm-4-flash-250414")


# 功能：发送固定测试请求，校验HTTP状态与回复内容，不输出密钥或原始错误正文。
def check_connection(
    api_key: str, transport: httpx.BaseTransport | None = None, *, model: str = MODEL
) -> dict:
    if model not in FREE_MODELS:
        raise ValueError("连接测试仅允许已确认的免费模型")
    if not api_key.strip():
        raise ValueError("未提供API Key")
    try:
        with httpx.Client(timeout=45, transport=transport) as client:
            response = client.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {api_key.strip()}"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "user", "content": "请用一句简短中文回复：连接测试成功。"}
                    ],
                    "max_tokens": 1024,
                    "stream": False,
                },
            )
    except httpx.TimeoutException:
        raise ValueError("请求超时，请稍后重试") from None
    except httpx.HTTPError:
        raise ValueError("网络连接失败，请检查网络") from None
    if not response.is_success:
        business_errors = {
            "1113": "账户欠费；先在控制台核对账号状态，不要仅凭429判断需要充值",
            "1302": "账号速率限制；降低请求频率，稍后重试",
            "1305": "模型当前访问量过大；稍后单次重试",
            "1308": "达到账号使用上限；在控制台查看重置时间",
            "1310": "达到每周或每月使用上限；查看控制台",
            "1311": "当前订阅套餐没有该模型权限；检查API产品和密钥类型",
            "1315": "该密钥仅限企业编程套餐；需使用通用模型API对应密钥",
        }
        try:
            code = str(response.json()["error"]["code"])
        except (ValueError, KeyError, TypeError):
            code = ""
        if code in business_errors:
            raise ValueError(
                f"HTTP {response.status_code} / 业务码 {code}：{business_errors[code]}"
            )
        explanations = {
            401: "API Key无效或已失效",
            403: "账号没有调用权限，请检查控制台",
            429: "触发限流或账号额度限制，请检查控制台后稍后重试",
        }
        raise ValueError(
            f"HTTP {response.status_code}："
            + explanations.get(response.status_code, "服务返回错误，请查看控制台或官方文档")
        )
    try:
        payload = response.json()
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError("响应格式异常，未取得最终回答") from None
    if choice.get("finish_reason") == "length":
        raise ValueError("输出达到token上限，未获得完整回复")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型未返回最终文字，不能视为连接测试通过")
    return {
        "status": "response_received",
        "model": model,
        "reply": content,
        "usage": payload.get("usage"),
    }


# 功能：优先使用环境变量，否则在本机隐藏输入密钥，执行连接测试。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FREE_MODELS, default=MODEL)
    args = parser.parse_args()
    try:
        api_key = os.getenv("ZHIPU_API_KEY", "").strip()
        if not api_key:
            api_key = getpass.getpass("请输入智谱API Key（输入不显示，按回车确认）：")
        result = check_connection(api_key, model=args.model)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, EOFError, KeyboardInterrupt) as exc:
        raise SystemExit(f"连接测试未完成：{exc}") from None


if __name__ == "__main__":
    main()
