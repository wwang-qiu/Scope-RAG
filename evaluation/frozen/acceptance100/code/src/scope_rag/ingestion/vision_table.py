"""使用免费视觉模型提取表格候选，结构检查不替代原图核对。"""

import base64

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, Field

from scope_rag.ingestion.html_table import parse_table

MODEL = "glm-4.6v-flash"
HEADERS = ["7天无理由退货场景", "商品类型", "举例"]


class TableExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table_html: str = Field(min_length=1)
    uncertainties: list[str]


# 功能：上传原图字节，提取表格HTML与疑点，不要求模型给政策结论。
def recognize_table(
    data: bytes, api_key: str, transport: httpx.BaseTransport | None = None
) -> dict:
    if not data or not api_key.strip():
        raise ValueError("图片或密钥为空")
    if len(data) > 5 * 1024 * 1024:
        raise ValueError("超出当前小样本图片大小预算")
    prompt = (
        "你是图片转录工具。逐字识别这张表格，保留全部表头、行列、跨行和跨列。"
        "不要解释政策，不要摘要，不要按常识补充。合并单元格只写一次，用rowspan/colspan表达，"
        "不要重复填成独立单元格。空格可清理，否定词、数字、标点、条件不能删除。"
        "看不清的文字用[不清晰]占位并加入uncertainties，不猜测。"
        '只输出JSON：{"table_html":"<table>完整表格</table>","uncertainties":[]}。'
        "只允许table/thead/tbody/tfoot/tr/th/td/br标签，不要脚本、样式或其他HTML。"
    )
    try:
        with httpx.Client(timeout=90, transport=transport) as client:
            response = client.post(
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                headers={"Authorization": f"Bearer {api_key.strip()}"},
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": base64.b64encode(data).decode("ascii")},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                    "thinking": {"type": "disabled"},
                    "max_tokens": 4096,
                    "stream": False,
                },
            )
    except httpx.TimeoutException:
        raise ValueError("视觉识别超时，未得到可用结果") from None
    except httpx.HTTPError:
        raise ValueError("视觉服务网络连接失败") from None
    if not response.is_success:
        code = ""
        try:
            candidate = str(response.json()["error"]["code"])
            if candidate in {"1113", "1302", "1305", "1308", "1220"}:
                code = f" / 业务码{candidate}"
        except (ValueError, KeyError, TypeError):
            pass
        raise ValueError(
            f"视觉服务HTTP {response.status_code}{code}；请检查账号权限或稍后再试，不自动重试"
        )
    try:
        payload = response.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("未正常结束")
        content = choice["message"]["content"].strip()
        if content.startswith("```json\n") and content.endswith("```"):
            content = content[8:-3].strip()
        extracted = TableExtraction.model_validate_json(content, strict=True)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ValueError("视觉结果JSON不合法或输出被截断") from None
    soup = BeautifulSoup(extracted.table_html, "html.parser")
    allowed = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "br"}
    if (
        any(tag.name not in allowed for tag in soup.find_all(True))
        or len(soup.find_all("table")) != 1
    ):
        raise ValueError("识别结果包含不支持标签或表格数量不符")
    table = parse_table(soup.table, HEADERS)
    return {
        "model": MODEL,
        "model_output": extracted.model_dump(),
        "table": table,
        "usage": payload.get("usage"),
        "review_status": "pending_image_comparison",
    }
