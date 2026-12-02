# Scope-RAG

面向电商售后政策的检索增强问答项目。处理网页正文、表格和图片流程图，回答保留适用条件与可追溯引用。

## 当前实现

截至2026-12-01，离线构建、在线问答、HTTP接口和本机网页均已实现。17篇官方政策形成404个知识块、491条父上下文记录。用户已确认人工审核完成；按快照、范围、冲突及截断条件判断，191块可默认检索，213块隔离。审核通过不代表政策当前有效，也不代表所有块均可使用。

| 环节 | 实现 | 主要边界 |
| --- | --- | --- |
| 采集与解析 | httpx、BeautifulSoup；PaddleOCR/PP-StructureV3辅助图片解析，保留人工校订结果 | 不补造未展示的流程和截断文字 |
| 切分 | 结构优先，段落、表格逻辑行、流程边分别处理，实际tokenizer检查长度 | 当前参数来自开发验证，未证明最优 |
| 向量化 | BGE-small-zh-v1.5，Tokenizers + ONNX Runtime，CLS与L2归一化 | 404×512 float32；模型放在项目外 |
| 检索 | Milvus FLAT/COSINE、中文BM25、RRF与BGE-reranker-base | 明确商家与品类，通用来源显式登记，未知范围不自动放开 |
| 证据与生成 | 必需父上下文、预算、来源哈希、E引用，DeepSeek结构化回答 | 有限输出规则可触发最多一次修正，不等于完整语义验证 |
| 服务与界面 | FastAPI、React、TypeScript、Vite；后端可直接提供构建页面 | 单机、独立问题问答；无订单执行和多轮语义记忆 |

离线：资料清单 → 保存原文与图片 → 分类型解析 → 校订审核 → 结构切分 → 向量化 → 快照校验 → Milvus。

在线：问题与商家/品类 → 范围及审核过滤 → 向量/BM25召回 → RRF融合 → 前10候选重排 → 前5证据与必需上下文组装 → DeepSeek → 引用和有限条件检查 → 答案与来源。

## 本机启动

环境：Python 3.11以上、Node.js满足frontend/package.json、Docker Desktop Linux容器。已有项目使用现成虚拟环境；首次安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[ingestion,retrieval,generation,milvus,hybrid,dev]"
```

模型、原始资料、解析结果和向量包需另行准备，安装依赖不会自动生成。权重默认位于 `C:\Users\Public\ScopeRAGModels`；PP-StructureV3使用独立解析环境。

在项目根目录启动数据库并构建网页：

```powershell
docker compose -f deploy/milvus/compose.yaml up -d
cd frontend
npm ci
npm run build
cd ..
.\scripts\start_web_api.ps1
```

按终端提示隐藏输入DeepSeek密钥，看到Uvicorn运行信息后保持终端开启。访问 **http://127.0.0.1:8002/**。网页与API同源，正常演示不需要另开5173。密钥不进入浏览器或仓库；启动脚本不会保存密钥。

开发前端时可另开终端运行 `cd frontend; npm run dev`，访问5173并代理到8002。Python源码自动重载为显式可选：`scripts/start_web_api.ps1 -Reload`；默认单进程启动。

## 检查与定位

- `/api/v1/health`：只检查API进程存活。
- `/api/v1/ready`：预检密钥配置、模型文件、快照完整性及Milvus集合是否存在；不调用收费模型，也不保证模型服务实时可用。
- `/docs`：HTTP接口说明。
- 每次请求返回 `X-Request-ID` 和耗时；错误响应包含稳定错误码及请求编号。日志仅记录编号、阶段和异常类型，不记录密钥、问题或政策正文。

问答错误区分运行环境、检索、证据版本和生成阶段。引用编号合法不等于结论正确。安装/激活/拆封/使用等常见条件的句内引用检查只覆盖有限模式；失败时最多修正一次，仍失败则报错。不会因限流或网络故障无限自动重试。

## 审核、索引与验证

人工确认位于 `evaluation/reports/manual-review-confirmation.json`，绑定当前17篇文件哈希。源文件变化需重新审核受影响版本。`scripts/refresh_reviewed_index.py`重建准入元数据，只有检索正文完全相同时才复用向量；不放开未解决冲突和未知范围。

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
.\.venv\Scripts\python.exe scripts/evaluate_web.py --suite reviewed
```

最后一条会通过本机后端进行真实模型调用并产生费用，候选材料开关关闭。`--suite fixes`仅运行两道生成修正题。`basic/images`是历史开发候选测试，不作为当前准入验收依据；其中历史预期可能尚未更新。

已有10题开发集的历史结果：dense Hit@10=0.8、hybrid=1.0；重排后Hit@5=1.0、MRR@10=0.95。这是早期已查看开发集的结果，快照后续发生变化，不能当作当前独立测试准确率。生成实际结果、问题和复核意见见本地 `evaluation/reports/`。

## 目录

```text
src/scope_rag/ingestion/  解析、切分、审核准入
src/scope_rag/retrieval/  向量、混合召回、重排与范围规则
src/scope_rag/generation/ 证据、DeepSeek适配和有限输出检查
src/scope_rag/api/        问答、存活与就绪接口
frontend/                React页面及构建配置
scripts/                 构建、启动、索引同步和评测
deploy/milvus/           数据库与Attu配置
data/                    本地原文、解析、知识块和向量
evaluation/              测试题与本地报告
tests/                   自动化回归
docs/                    需求、工作流和学习记录
```

## V1边界与剩余工作

本项目是可演示的本地政策问答原型。退款冲突、未确定范围和部分截断内容仍隔离；政策有效日期未完全核实。已完成24题首轮验收及针对性开发复测；外部盲测和全新环境复现尚未完成。公网鉴权、用户隔离、订单操作、多轮记忆和流式输出不属于当前版本交付范围。

旧入口 `scripts/ask_policy.py` 使用汽车用品小样本和智谱，与当前Milvus/DeepSeek入口分开；默认演示使用网页和 `scripts/milvus_policy.py ask`。

更多说明：[网页启动](frontend/README.md)、[Milvus部署](deploy/milvus/README.md)、[需求](docs/v1-requirements.md)、[工作流](docs/v1-workflow.md)。

2026-12-01按用户要求移除电脑自营图片1及其16个流程知识块；该篇29个其他正文/标题块保持不变，其他来源同类图不受影响。

流程图可用性：用户显式询问流程图时，若当前商家与品类整个范围内没有可用流程边，程序直接说明当前未提供相关资料，返回 insufficient_evidence 与 generation_calls=0；不会推断官方原图缺失。该分支不影响普通正文问答。

2026-12-01当前快照的9题HTTP开发回归：请求与审核过滤均通过，3道已移除流程图问题零生成调用；电脑正文分组与可选路径保留。轮胎回答冗长、退款时效拒答引用过多仍作为质量改进项保留。不是独立测试准确率。实际回答与逐题复核见 evaluation/reports/web-reviewed-acceptance.json。

V1最终支持范围与213条隔离项的处理决定见 [V1支持范围](docs/v1-supported-scope.md)。本版本固定使用191个准入块；其余按退款冲突66、商家待拆分13、服务标识23、通用范围103、截断8分组保留。第三方软件电脑办公已有16条专属准入块，页面已补上对应品类入口；这不代表第三方所有品类的售后细则均已覆盖。

新增24题冻结验收的首次结果见 [首次验收报告](docs/v1-acceptance-report.md)：18道可回答题的指定条款均为第1名，但HTTP仅18/24成功，存在6次生成阶段执行失败和部分条件表述问题。检索命中不等于答案准确率；首次失败保留，未改题重跑刷成绩。

内容校验补充：厂家可能调整包装等说明不能被扩写成拒绝描述不符售后的新判定；证据不足结论不使用无关条款作证明，有依据的已知事实可分句保留引用。新增检查仍属有限模式，失败最多修正一次，不代表完整语义验证。首次验收与后续开发回归分开保存。


交付复现、资料包和演示步骤见 [V1交付说明](docs/v1-delivery.md)。Python本机依赖版本见 `requirements-v1-windows.txt`。


V1收尾：演示、面试讲述和简历表述见 [演示与面试准备](docs/v1-demo-and-interview.md)；公开评测摘要见 [结果摘要](evaluation/v1-results-summary.json)。2026-12-02已通过用户截图核对三种网页场景，未据此宣称全量正确。
