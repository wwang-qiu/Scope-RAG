# Scope-RAG

面向电商售后政策的检索增强问答项目。支持正文、表格和图片资料解析，按商家、品类和审核准入检索，返回带原文引用的答案；通过有界工作流组合政策问答与模拟业务工具。

## 当前能力

截至2026-12-05，本地语料为17篇京东公开政策、404个知识块、491条父上下文记录。404块均保留向量和来源，其中191块默认可检索、213块隔离。人工文字核对、检索准入、政策当前有效性是三件不同的事。

| 环节 | 工具与实现 | 输入 → 输出 |
| --- | --- | --- |
| 采集解析 | HTTPX、BeautifulSoup，PaddleOCR/PP-StructureV3辅助图片解析与校订 | URL清单 → 原始HTML/图片 → body.md、structure.json、parse.json |
| 结构切分 | 按章节、段落、表格逻辑行和流程边组织，超长再分窗 | structure.json及图片结构结果 → chunks.json、parents.json、manifest.json、preview.md |
| 向量化入库 | Tokenizers、ONNX Runtime、BGE-small-zh-v1.5；Milvus FLAT/COSINE | 知识块 → 404×512 float32向量、正文、元数据及索引 |
| 混合检索 | 中文BM25、向量召回、RRF、BGE-reranker-base | 问题与固定范围 → 排序后的候选及必要父上下文、例外关联 |
| 自适应问答 | 规则路由；固定交流、单轮检索、最多3轮检索；DeepSeek结构化输出 | 问题、会话、证据 → 答案、状态、引用、调用轨迹 |
| 工作流与工具 | LangGraph、原生Function Calling、受控JSON Skill、本地函数/MCP | 统一请求计划 → 模拟工具结果、政策回答、逐任务完成状态 |
| 上下文与记忆 | 历史原话抽取、可逆证据元数据去重；短期内存和可选SQLite | 用户问题历史 → 消歧上下文；不把旧回答作为政策证据 |
| 服务界面 | FastAPI、React、TypeScript、Vite | 本机网页/API，展示引用、任务状态、工具事实和诊断轨迹 |

离线统一处理全部语料：来源清单 → 采集 → 分类型解析 → 核对与准入 → 结构切分 → 向量化 → 快照一致性检查 → Milvus。阶段中出现的旧版本报告仅作为历史证据，不是并行运行的另一套知识库。

在线先做请求计划，区分交流、政策、模拟工具及混合任务。订单事实必须经工具读取和类型校验，再传给政策分支；物流查询等业务子问题与政策子问题分开。各任务分别返回结果，部分失败保留已有结果并标记partial，不能只凭HTTP 200判断全部成功。详见[整体工作流](docs/architecture.md)。

## 启动

需要Python 3.11以上、符合frontend/package.json的Node.js、Docker Desktop Linux容器。在线、离线解析、OCR及开发依赖已拆分，入口见[依赖说明](requirements/README.md)。模型、原始资料、解析与向量数据另行准备；克隆代码不会自动获得可用知识库。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/runtime.txt
docker compose -f deploy/milvus/compose.yaml up -d
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/milvus_policy.py import
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
cd frontend
npm ci
npm run build
cd ..
.\scripts\start_web_api.ps1
```

隐藏输入DeepSeek密钥后，保持终端运行，打开 **http://127.0.0.1:8002/**。正常演示网页由后端提供，不需要另开5173。`.env.example`只列配置，启动脚本不会自动加载.env；密钥不会写入仓库或浏览器。默认模型目录为`C:\Users\Public\ScopeRAGModels`，OCR使用独立解析环境。

`/api/v1/health`检查进程；`/api/v1/ready`检查本机依赖、配置与快照，不进行收费模型实时探测；`/docs`查看接口。默认单进程、不自动重载。启动、MCP、记忆和连接拒绝排查见[部署说明](docs/deployment.md)。

## 验证结果

| 验证 | 已记录结果 | 适用范围 |
| --- | --- | --- |
| 自动化回归与前端 | 2026-12-05：170项通过；TypeScript检查与生产构建通过 | 程序行为与构建检查，不是回答准确率 |
| 100题首次对照 | 80题块级P@1：83.75%→95.00%；R@3：78.33%→96.04% | 已知政策的新措辞查询留出；包含检索及提示词改进 |
| 生成质量 | 首次有效答案87/100→98/100；声明级Faithfulness 97.08%→98.64% | 模型辅助＋失败评审来源补充，仅有效回答子集；原评分分歧保留 |
| 检索消融 | 18题Hit@1：向量83.33%、融合88.89%、重排100% | 同一开发题集、指定证据；本地精确向量参考，不是Milvus性能评测 |
| 历史24题首轮 | HTTP成功18/24；18道可回答题指定证据Top-1 | 原快照、助手标注，失败及内容问题保留 |
| 回答对照 | 4题×单轮/多轮，完整性单轮4/4、多轮3/4 | 助手对照原文复核；共享时限条件曾遗漏，修正后另存定向复测 |
| 协议与组合任务 | MCP stdio/HTTP、持久记忆、工具与政策组合均有本地验证报告 | 初次混合回答误报物流缺失的失败保留，修正后另存单题复测 |

不引用参考项目的成绩，不把HTTP成功、引用合法或指定证据命中写成答案正确率。报告、快照与失败记录见[评测说明](docs/evaluation.md)和[机器可读摘要](evaluation/results-summary.json)。

## 边界

这是本机演示项目，没有公网鉴权、多租户隔离、流式输出、高并发或全新机器复现结论。只提供DEMO-1001、DEMO-1002模拟订单；物流、退款金额试算、售后草稿均不接入真实京东系统，草稿不提交，试算不代表资格审批。

规则路由不是训练的分类器；多轮检索不是完整复现论文训练流程。历史压缩基于6000字符预算，不声称128K上下文能力。长期记忆默认关闭，只保存用户问题，可删除。政策有效日期、新旧退款冲突和未知范围仍有限制；213块隔离不等于213处OCR错误。近期曾出现8002连接拒绝，现有证据不足以确认自动退出根因，不宣称稳定性问题已全部解决。

## 目录与阅读

```text
src/scope_rag/ingestion/   解析、切分、审核准入
src/scope_rag/retrieval/   向量、混合召回、重排、范围和例外关联
src/scope_rag/generation/  证据、模型接口、工具调用与有限校验
src/scope_rag/pipelines/   请求计划、自适应RAG与LangGraph编排
src/scope_rag/tools/       模拟业务注册表及MCP
src/scope_rag/             上下文、短期与长期记忆、Skill配置加载
skills/                   受控JSON能力配置
frontend/                 本机问答页面
scripts/                  构建、启动、导入及评测
deploy/milvus/            数据库与Attu
data/                     本地数据，模型另存
evaluation/               题集、评测摘要与本地报告
tests/                    自动化回归
docs/                     需求、设计、部署与面试材料
```

统一数据路径为`data/processed/<source>/<snapshot>/parsed/`、`data/processed/chunks/`、`data/vectors/policies/`。当前集合为`scope_policy_candidates_64052ee03900df8f`，实际以本地快照和verify为准。

[需求](docs/requirements.md) · [工作流](docs/architecture.md) · [工作流开发历史](docs/history/workflow-development.md) · [部署](docs/deployment.md) · [网页](frontend/README.md) · [数据库](deploy/milvus/README.md) · [面试与演示](docs/demo-and-interview.md) · [范围与冲突](docs/policy-scope-and-conflicts.md)

路由与检索循环含开源改编复用，相关MIT许可及模块见[第三方声明](THIRD_PARTY_NOTICES.md)。

动态证据选择仅用于单轮简单问题，复杂问题和多轮保留宽证据，必需父上下文与已登记例外照常补齐。12题已知开发集在最终证据集合口径下精确率20.63%→72.30%，该历史12题召回率为95.83%，平均5.25→2.42条；扩大到80题后曾发现召回损失，当前已修复负分清空与结构限定漏召回，不能将12题结果推广为整体结论。可用SCOPE_RAG_DYNAMIC_EVIDENCE=0回退，详见评测说明。

当前100题查询措辞留出评测：同一80道可回答题、知识块级口径，基础检索P@1 83.75%、R@3 78.33%，修复后完整检索管线P@1 95.00%、R@3 96.04%。优化包含扩大重排候选及结构限定补召回，不能归因于单一模块。题目基于已知政策与旧金标重新措辞，不是外部盲测。生成与审计已结束：首次有效答案87/100→98/100；有效回答的声明级Faithfulness 97.08%→98.64%。无依据断言回答为1/85→0/91，未知断言另列，不写线上零幻觉或下降100%。15条首次失败单独补测，9条通过、6条基础组仍失败，不覆盖首次成绩。完整口径见[公开评测摘要](evaluation/acceptance100-summary.json)、[评测说明](docs/evaluation.md)及[项目收尾](docs/project-closeout.md)。