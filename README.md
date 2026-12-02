# Scope-RAG

面向电商售后政策的检索增强问答项目。处理网页正文、表格和图片流程图，回答保留适用条件与可追溯引用。

## 当前实现

截至2026-12-02，离线构建、在线问答、HTTP接口和本机网页均已实现。17篇官方政策形成404个知识块、491条父上下文记录。用户已确认人工审核完成；按快照、范围、冲突及截断条件判断，191块可默认检索，213块隔离。审核通过不代表政策当前有效，也不代表所有块均可使用。

| 环节 | 实现 | 主要边界 |
| --- | --- | --- |
| 采集与解析 | httpx、BeautifulSoup；PaddleOCR/PP-StructureV3辅助图片解析，保留人工校订结果 | 不补造未展示的流程和截断文字 |
| 切分 | 结构优先，段落、表格逻辑行、流程边分别处理，实际tokenizer检查长度 | 当前参数来自开发验证，未证明最优 |
| 向量化 | BGE-small-zh-v1.5，Tokenizers + ONNX Runtime，CLS与L2归一化 | 404×512 float32；模型放在项目外 |
| 检索 | Milvus FLAT/COSINE、中文BM25、RRF与BGE-reranker-base | 明确商家与品类，通用来源显式登记，未知范围不自动放开 |
| 证据与生成 | 必需父上下文、预算、来源哈希、E引用，DeepSeek结构化回答 | 有限输出规则可触发最多一次修正，不等于完整语义验证 |
| 服务与界面 | FastAPI、React、TypeScript、Vite；后端可直接提供构建页面 | 单机、短期会话消歧；无订单执行、持久会话和流式输出 |

离线：资料清单 → 保存原文与图片 → 分类型解析 → 校订审核 → 结构切分 → 向量化 → 快照校验 → Milvus。

在线：问题与短期会话消歧 → 复杂度路由。白名单交流直接回复；政策问题按商家/品类和准入过滤，执行单轮或有界多轮检索。每轮使用向量/BM25召回、RRF和重排，组装证据后生成并检查引用，最多修正一次。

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

最后一条会通过本机后端进行真实模型调用并产生费用，候选材料开关关闭。`--suite fixes`仅运行两道生成修正题。当前HTTP评测入口仅保留reviewed和fixes，均默认关闭候选材料。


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

## 当前边界与剩余工作

本项目是可演示的本地政策问答原型。退款冲突、未确定范围和部分截断内容仍隔离；政策有效日期未完全核实。已完成24题首轮验收及针对性开发复测；外部盲测和全新环境复现尚未完成。公网鉴权、用户隔离、订单操作、持久化会话和流式输出不属于当前版本交付范围。


更多说明：[网页启动](frontend/README.md)、[Milvus部署](deploy/milvus/README.md)、[需求](docs/requirements.md)、[工作流](docs/architecture.md)。

## 验证结果

| 检查 | 已观察结果 | 解释 |
| --- | --- | --- |
| 自动化测试 | 96项通过；Ruff、依赖检查、前端安装构建通过 | 验证程序行为，不代表问答准确率 |
| 24题冻结首轮 | 18题指定证据全部Top-1；HTTP成功18/24 | 小集合、助手标注；存在6次执行失败及内容问题 |
| 6题忠实表达开发回归 | HTTP成功6/6，目标问题改善 | 已用于修改，不是独立成绩 |
| 网页演示 | 普通规则、复杂条件、资料不足三种可见结果符合检查重点 | 用户截图未展开全部引用 |

原始失败不覆盖。评测口径、问题与后续回归见 [验收报告](docs/evaluation.md)；公开摘要和原报告哈希见 [评测摘要](evaluation/results-summary.json)。不要把指定证据命中或HTTP成功写成答案正确率。

## 交付与演示

- [复现和排错](docs/deployment.md)：环境、资料包、模型目录、启动顺序和常见问题。
- [演示与面试](docs/demo-and-interview.md)：三分钟演示、代码入口、取舍和简历表述。
- [支持范围](docs/supported-scope.md)：191条准入及213条隔离项的边界。

Python版本快照见requirements-windows.txt，前端依赖使用package-lock.json。Git仓库不含本地资料包、原始资料、模型权重及完整运行报告；克隆代码不等于已有可用知识库。见交付说明准备资料和外部模型。

统一数据目录：`data/processed/<source>/<snapshot>/parsed/`、`data/processed/chunks/`、`data/vectors/policies/`。只有一套问答入口：网页/API或`scripts/milvus_policy.py ask`。当前96项测试覆盖保留的全量流程；已移除旧汽车样本入口及其18项测试。路径迁移后集合为`scope_policy_candidates_64052ee03900df8f`，原评测报告保留原快照，不声称重新完成全量生成评测。

## 自适应回答与对话

| 分支 | 当前实现 |
| --- | --- |
| 直接交流 | 你好、谢谢、身份与功能等精确白名单，固定回复，零检索、零生成调用；不让政策问题绕过证据 |
| 单轮检索 | 一轮混合召回、重排、前5证据及必要上下文，然后生成与引用检查 |
| 多轮检索 | 检索→结构化充分性评估→补充查询→再次检索；按ID累计，针对原问题重排，最多3轮，组装上限10条且受原证据预算限制 |
| 回答修正 | 引用或有限条件检查失败最多修正一次；与多轮检索是不同环节 |
| 短期会话 | 最多6条用户问题、30分钟过期、128个本机会话；追问通过结构化改写消歧，历史回答不当政策证据 |

自动路由采用明确规则，不宣称训练了复杂度分类器。页面可指定单轮/多轮，展示实际轮数、查询和总模型调用数；多轮有充分证据时可在第1轮停止。每轮固定商家、品类、准入和快照。重复查询、无新候选、到达上限会停止；评估故障返回服务错误，不冒充知识缺失。模型的充分性判断不是事实验证。

CLI问答也复用同一API，需先启动8002服务：

```powershell
.\.venv\Scripts\python.exe scripts/milvus_policy.py ask "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --strategy single
```

返回的session_id可通过`--session-id`继续追问。新建会话或更换范围会清空上下文；服务重启会丢失内存会话。当前是本机原型，不提供公网多用户身份隔离。

新增分支已通过96项单元回归、前端构建以及真实Milvus/ONNX配合模拟生成传输的集成验证；该集成验证包含真正的第二轮检索，不是模型质量分数。真实模型开发复测单独记录到`evaluation/reports/adaptive-live-*.json`。96项由保留的80项与新增16项构成，不覆盖历史报告中的测试数量。

路由与检索循环有改编复用，原始MIT许可和涉及模块见[第三方声明](THIRD_PARTY_NOTICES.md)。
