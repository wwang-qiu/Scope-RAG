# 工作流开发与定向验证历史

历史开发记录，测试数量及待执行状态只表示当时阶段；当前实现见[系统架构](../architecture.md)。

# 扩展工作流与验收

## 当前执行顺序

1. 用户选择商家、品类、问答策略和工作流；是否保存长期记忆由用户主动开启。
2. 读取同会话同范围的短期或SQLite历史；去重、滑动窗口和抽取式摘要保留相关用户原话。
3. LangGraph准备节点选择政策分支或模拟工具分支。纯政策问题仍进入既有自适应RAG。
4. 工具分支从本地Skill目录加载可用函数定义，由DeepSeek原生Function Calling产生调用。
5. 参数白名单、用户给定的模拟订单号和所选范围校验通过后，调用本地函数或MCP服务。
6. 最多2轮工具规划、每轮最多4次调用；重复调用去重，工具失败显式保留，不静默重试。
7. 混合问题继续政策检索；政策证据始终来自本轮RAG，工具结果不是官方政策。
8. 工具数据使用确定性展示；政策答案保留原引用校验与一次修正上限，最后返回图节点轨迹。

## 新能力的边界

- 历史压缩采用用户原话抽取，保留最近内容和相关旧问题，不生成虚构记忆。
- 证据压缩采用可逆元数据去重，text、范围、条件、父上下文不删改。
- 历史字符预算6000；证据预算沿用BGE参考3000 token和12000字符；全提示词字符护栏仍在。
  没有宣称已支持128K生成上下文，BGE计数也不是DeepSeek精确token数。
- 长期记忆为本地SQLite，默认关闭，最多128会话、每会话64条用户问题、30天到期。
  不保存模型答案或API密钥；清除会话同时删除持久数据。此为本机演示，不具备多租户鉴权。
- Skill是本项目的受控JSON能力目录，非任意脚本执行器，也不冒充其他产品的Skill协议。
  每次请求重新加载；无HTTP上传接口，新增工具必须先注册严格参数Schema。
- 模拟订单只有DEMO-1001和DEMO-1002。物流、金额试算、售后草稿全部是模拟业务。
  草稿未提交，金额试算不代表退货资格获准，不连接京东订单系统。

## 使用方法

启动后端后，在页面选择LangGraph，输入“查订单DEMO-1001的物流”，品类选汽车用品。
退款试算使用明确的分单位：“订单DEMO-1001，假设扣费100分，试算退款金额”。
查询DEMO-1002时品类改为电脑。纯政策问题无需输入订单号，仍按原问答流程处理。

本地MCP stdio由客户端按需启动固定子进程，无需手工启动服务。
也支持Streamable HTTP：

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m scope_rag.tools.mcp_server --http --port 8004
```

在启动问答后端的终端配置 `SCOPE_RAG_MCP_URL=http://127.0.0.1:8004/mcp`，再选择MCP后端。
管理员也可配置兼容的HTTPS服务；用户问题和模型不能改变服务URL。
外部服务需匹配当前四个工具及返回结构；没有宣称已验收任意第三方服务。

## 评测命令与口径

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/smoke_extensions.py
.\.venv\Scripts\python.exe scripts/evaluate_ablation.py
.\.venv\Scripts\python.exe scripts/evaluate_quality.py --limit 6 --judge
```

质量对照命令要求运行中的后端，且会调用生成及评审模型；评审密钥隐藏输入，不放进参数或文件。
单轮与多轮按同题比较，报告正确率、范围、已判声明支持率和不受支持声明比例；未知、未评审和服务错误单列。
自动评审不是人工真值，声明抽取也可能不穷尽，结果需要人工抽查。

当前本地检索对照采用真实BGE、BM25和重排模型，在18道已知开发题上：

| 方法 | 指定证据Hit@1 | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| 纯向量 | 83.33% | 100% | 0.9167 |
| 混合召回与RRF | 88.89% | 100% | 0.9444 |
| 再加重排 | 100% | 100% | 1.0000 |

相对纯向量，Hit@1分别增加5.56和16.67个百分点。不是相对百分比，也不是回答准确率。
使用同快照本地精确向量参考实现，不代表Milvus服务性能或独立盲测成绩。
指定证据标签不穷尽全部相关材料，报告中的designated precision/recall不能省略限定词。

本轮真实大模型质量对照未运行时，不得写成已有幻觉率或质量提升结果。
报告：`evaluation/reports/retrieval-ablation.json`、`extensions-smoke.json`及真实运行后产生的
`answer-quality-comparison.json`。所有失败同样应保留。

## 技术资料

- LangGraph StateGraph https://reference.langchain.com/python/langgraph/graph/state/StateGraph
- MCP Python SDK v1接口分支 https://github.com/modelcontextprotocol/python-sdk/tree/v1.x
- DeepSeek原生工具调用 https://api-docs.deepseek.com/guides/tool_calls/

本项目锁定langgraph 1.2.25、MCP SDK 1.30.0，不混用MCP 2.x客户端API。


## 本次新增文件位置

以下均相对于项目根目录 `C:/Users/爽爽/Documents/Codex/Scope-RAG`。

| 文件 | 用途 |
| --- | --- |
| src/scope_rag/context.py | 三阶段历史压缩与可逆证据压缩 |
| src/scope_rag/long_memory.py | SQLite持久化用户问题记忆 |
| src/scope_rag/evaluation.py | 质量评审结构与指标分母 |
| src/scope_rag/generation/tool_calls.py | 原生Function Calling请求 |
| src/scope_rag/pipelines/graph_qa.py | LangGraph有界工作流 |
| src/scope_rag/skills.py | 热加载Skill目录 |
| skills/order_tracking.json | 模拟订单与物流Skill |
| skills/refund_preview.json | 模拟退款试算Skill |
| skills/return_draft.json | 未提交售后草稿Skill |
| src/scope_rag/tools/__init__.py | 工具包入口 |
| src/scope_rag/tools/registry.py | 共享工具Schema与执行器 |
| src/scope_rag/tools/demo_orders.json | 模拟订单样例 |
| src/scope_rag/tools/mcp_client.py | MCP stdio与HTTP客户端 |
| src/scope_rag/tools/mcp_server.py | 两种传输共用的MCP服务 |
| scripts/evaluate_ablation.py | 同题检索对照 |
| scripts/evaluate_quality.py | 单轮多轮生成及声明评审 |
| scripts/smoke_extensions.py | 真实MCP与记忆验收 |
| tests/test_context_memory.py | 扩展功能与API测试 |
| docs/history/workflow-development.md | 原扩展工作流文档归档 |

此前新增的政策关联模块、关联JSON、测试与evaluate_policy_relations.py继续保留。
本轮报告保存在evaluation/reports/retrieval-ablation.json和extensions-smoke.json；
真实质量比较报告须执行质量命令后产生，不以未运行的结果占位。


## 真实服务验收记录

2026年12月04日已在运行中的后端完成真实DeepSeek调用：本地模拟物流、MCP退款试算、
MCP退货草稿、政策引用、持久记忆追问与清除后不再继承记忆均通过。
记录见 `evaluation/reports/extensions-live.json`。

4道开发题分别以单轮和多轮采集，共8份回答。采集期间出现服务连接中断，保留6项
ConnectError尝试；用户重启后只补测未取得答案项，不覆盖最初失败。
助手对照本次来源逐条审核，单轮4份条件完整；多轮有1份共享物流限定表达歧义。
这属于条件完整性问题，不能因为各个事实和引用都有支持就判整份答案合格。
数据见 `answer-quality-comparison.json` 与 `answer-quality-review.json`；不是独立人工盲评。

已补充共享周期限定检查和3项回归测试；重启后仅对问题V03进行真实多轮复测。
答案明确说明代检与代修两者均不含物流，且保留维修周期可能延长。
复测见 `shared-timing-recheck.json`，脚本为 `scripts/history/recheck_shared_timing.py`。
初次8份报告保持原样，不把定点修正混算成新版本整体准确率。

本轮完整回归122项通过，静态检查通过。小规模已知题验证不能证明全项目零幻觉，
也不代表生产稳定性或并发压测通过。新增真实验收脚本为
`scripts/verify_live_extensions.py`，共享条件测试为 `tests/test_shared_timing.py`。


## 已有模块的统一衔接

新增 `src/scope_rag/pipelines/request_plan.py` 在分流前解析本轮需求及用户历史，
记录原问题、补全后的问题、模拟订单编号、工具任务与独立的政策子问题。
这仍是规则式任务理解，不声称覆盖所有自然语言或训练了意图模型。

1. 工具追问先从当前同范围会话中确认订单；若最近一条相关历史有多个订单，要求用户明确。
2. 混合问题分别执行业务查询与政策查询，不再由两个节点重复检查不同的关键词决定是否漏掉任务。
3. 具体订单政策判断会读取并校验商品、安装状态、商家及品类；事实使用独立case_facts字段。
   这些是模拟业务事实，不是官方条款，不能伪造成E引用。它们同时用于召回、重排、证据评估和生成。
4. 政策模型只处理policy_question，物流结果由工具展示，避免同一个答案一边说查到物流一边说缺少物流证据。
5. 结束时逐项检查task_results。漏执行或失败不会因其他任务成功被覆盖。
   completion_status=partial表示部分完成，同时整体status不得为answered。
6. 已成功的相同工具调用按参数复用；失败也不自动重复请求。
   最多2轮、每轮4个模型工具调用，政策所需订单上下文另有最多2次固定读取。
7. 压缩证据在生成边界先还原再核对规范证据；合法压缩可通过，文字或业务事实被篡改仍拒绝。

相关文件：`pipelines/graph_qa.py`、`pipelines/adaptive_qa.py`、`pipelines/qa.py`、
`generation/deepseek.py`、`frontend/src/main.tsx`。
新增测试为 `tests/test_workflow_connections.py`，覆盖14项组合与边界场景。

真实验收脚本 `scripts/verify_workflow_connections.py`；报告为
`evaluation/reports/workflow-connections-live.json`。首次工程状态检查通过，
后续文本审核发现政策子答案错误声称缺少物流信息，原结果已标为存在输出冲突，不能作为全部通过。
修正后仅用 `scripts/history/recheck_mixed_workflow.py` 复测一题，结果另存
`evaluation/reports/workflow-connections-recheck.json`，不覆盖首次结果。


### 衔接修正后的验收结果

重启后对同一道MCP物流加无理由退货问题进行真实复测，7项检查全部通过：
新政策子问题不再包含物流查询，物流工具确实完成，政策回答有原文引用，
安装状态来自核验后的模拟订单事实，最终文字没有错误声称缺少物流信息。
结果见 `workflow-connections-recheck.json`；原始有冲突的结果保留，不改标成通过。
当前完整回归136项通过，14项组合专项测试通过，静态检查与前端构建通过。
以上为定向开发验证，不代表任意混合自然语言问题或生产并发场景均已覆盖。
