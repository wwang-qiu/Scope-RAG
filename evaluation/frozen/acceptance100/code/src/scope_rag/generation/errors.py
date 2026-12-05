"""将已知生成异常映射为稳定错误码，不返回原始异常或模型输出。"""


# 功能：仅匹配程序产生的已知错误前缀，其他异常保留通用分类。
def generation_error(exc):
    message = str(exc)
    categories = (
        (("回答引用了", "正常回答必须"), "citation_validation_failed", "回答引用检查未通过"),
        (
            ("回答遗漏", "回答同时包含", "句内引用", "政策解释超出", "证据不足结论"),
            "answer_rule_failed",
            "回答条件或限定检查未通过",
        ),
        (("DeepSeek HTTP",), "model_http_error", "模型平台请求失败，请检查平台状态"),
        (
            ("DeepSeek请求超时", "DeepSeek网络连接失败"),
            "model_connection_failed",
            "模型平台连接失败或超时",
        ),
        (
            ("完整问题、证据和系统提示超过",),
            "generation_input_budget_exceeded",
            "生成输入超过预算，需缩减证据",
        ),
        (
            ("DeepSeek未正常完成",),
            "model_output_incomplete",
            "模型输出未正常完成，不能采用截断内容",
        ),
        (
            ("DeepSeek JSON", "DeepSeek content", "DeepSeek结果", "DeepSeek返回", "DeepSeek响应"),
            "model_response_invalid",
            "模型返回的结构化结果不合格",
        ),
    )
    for prefixes, code, detail in categories:
        if message.startswith(prefixes):
            return code, detail
    return "generation_failed", "模型调用或回答校验未通过"
