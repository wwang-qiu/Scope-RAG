"""模拟视觉服务验证请求及结构校验，不证明真实识别准确率。"""

import json
import unittest

import httpx

from scope_rag.ingestion.vision_table import MODEL, recognize_table


class VisionTableTests(unittest.TestCase):
    # 功能：验证图片上传、模型选择和表格合并关系解析。
    def test_request_and_structure(self):
        html = (
            "<table><tr><th>7天无理由退货场景</th><th>商品类型</th><th>举例</th></tr>"
            '<tr><td rowspan="2">不适用</td><td>类别甲</td><td>举例甲</td></tr>'
            "<tr><td>类别乙</td><td>举例乙</td></tr></table>"
        )

        # 功能：返回可控视觉结果并验证请求没有使用文本模型。
        def respond(request):
            request_data = json.loads(request.content)
            self.assertEqual(request_data["model"], MODEL)
            self.assertEqual(
                request_data["messages"][0]["content"][0]["image_url"]["url"], "dGVzdA=="
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"table_html": html, "uncertainties": []})
                            },
                        }
                    ]
                },
            )

        result = recognize_table(b"test", "test-key", httpx.MockTransport(respond))
        self.assertEqual(result["table"]["grid"][1][0], result["table"]["grid"][2][0])
        self.assertEqual(result["review_status"], "pending_image_comparison")

    # 功能：验证繁忙响应及非JSON结果不会被误报为识别成功。
    def test_failures(self):
        for status, payload in [
            (429, {"error": {"code": "1305"}}),
            (200, {"choices": [{"finish_reason": "stop", "message": {"content": "不是JSON"}}]}),
        ]:
            transport = httpx.MockTransport(
                lambda request, s=status, p=payload: httpx.Response(s, json=p)
            )
            with self.assertRaises(ValueError):
                recognize_table(b"test", "test-key", transport)


if __name__ == "__main__":
    unittest.main()
