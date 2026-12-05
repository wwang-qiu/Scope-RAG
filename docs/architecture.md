# 系统架构与整体工作流

更新日期：2026-12-04。统一语料、统一向量包，LangGraph组合现有模块，不另建第二套政策问答链路。

## 离线知识库

来源清单 → HTTPX下载原始HTML与图片 → 结构检查与分类 → BeautifulSoup解析正文/原生表格 → 图片OCR及结构识别 → 校订与人工核对 → 范围、冲突和版本准入 → 结构切分 → BGE向量化 → 快照校验 → Milvus导入与一致性验证。

| 阶段 | 主要输入 | 主要输出与约束 |
| --- | --- | --- |
| 采集 | 官方政策URL、来源ID、范围 | raw下page.html、record.json及assets；保存字节与哈希 |
| 解析 | 原始HTML和图片 | parsed/body.md供阅读，structure.json供机器处理，parse.json记录解析状态与来源 |
| 图片 | 本地图、OCR/表格/流程结构 | 解析结果存images目录，通过recognized_content_path引用；保留审核状态，不把路径本身切成正文 |
| 切分 | structure.json各block及图片校订结果 | chunks.json、parents.json、manifest.json、preview.md；500字符窗口、60字符重叠、最多480 BGE token |
| 编码 | chunk正文与配置 | embeddings.npy、对应chunks/parents与manifest；CLS、L2归一化，404×512 float32 |
| 入库 | data/vectors/policies完整快照 | Milvus每行含chunk_id、vector、text、范围、准入及metadata；491父记录不等于491向量 |

段落在长度允许时完整保留；超长才分窗。表格展开rowspan/colspan后按带表头、共享条件的逻辑行表达；流程图按已确认方向和条件形成流程边，必要父上下文单独引用。不是对整个HTML标签串机械截断，也不是通过embedding寻找语义断点。

当前17篇、404块、191准入、213隔离。隔离主原因互斥统计为范围103、退款冲突66、服务标识23、混合商家13、截断8。范围/有效性判断不由OCR置信度代替。

## 在线统一入口

网页/API → 请求校验、会话与预算 → request_plan统一计划 → 选择普通RAG或LangGraph → 汇总逐任务结果 → 返回完成状态、引用、轨迹和用量。

request_plan记录原问题、消歧问题、订单ID、工具任务、是否需要政策以及policy_question。混合请求的物流查询等子问题不交给政策模型判断“是否查得到”；政策子问题保留必要业务条件。最多2个订单；历史订单不明确或多订单歧义先澄清。自动规划是规则实现，不是已训练意图分类器。

### 政策RAG子流程

1. 精确交流白名单使用固定回复，0次检索/模型调用。其他政策问题走单轮或最多3轮检索。
2. 当前问题用与建库一致的BGE编码。商家、品类、准入和快照固定；向量与中文BM25每路20候选。
3. RRF按排名融合，常数60；前20交给BGE交叉编码重排；表格行及其章节限定、明确面向具体商品的文档级详情页限定按结构补齐，保留来源和范围。单轮组装最多5条证据，多轮累计去重后针对原问题重排，最多10条。
4. 按登记关系单跳补充必要限制，最多补4块；同来源、范围及版本绑定，必要限制缺失时移除对应锚点。当前8条关系，未覆盖全部业务规则。
5. 组装正文、元数据及必要父上下文，校验哈希和规范来源。预算3000 BGE参考token、12000字符；全提示词另有16000字符护栏，不等同DeepSeek精确token数。
6. 多轮通过结构化充分性评估决定停止或改写查询。证据充分、重复查询、无新查询、无新候选、到达上限均停止。评估故障是服务错误；到上限仍不足不能硬答。
7. DeepSeek返回answered、insufficient_evidence或needs_clarification。E引用必须映射本轮规范证据；P只表示父上下文。编号校验与有限条件检查失败最多修正一次，仍失败报错。没有完整自动语义证明。

### LangGraph和业务工具

图编排复用统一计划、自适应RAG、证据组装与校验。选择受控JSON Skill → 原生Function Calling → 严格Schema校验 → 本地函数或MCP → 工具结果汇总 → 必要时政策RAG → 逐任务合并。

工具规划最多2轮，每轮4次调用；另有最多2次订单上下文读取，重复调用去重。工具的原生模型规划次数、工具执行次数与检索轮数分别统计，不能混算。纯政策通常1次生成，多轮和修正会增加调用，实际以trace/usage为准。

注册表提供get_demo_order、track_demo_order、preview_demo_refund、draft_demo_return。仅两个模拟订单。OrderFacts只接受经Schema和来源校验的商家、品类、安装状态等事实；不能由用户随意声明工具结果。校验过的事实可约束查询，但不授予退款资格，不作为官方E证据。

MCP使用SDK协议，支持自动子进程stdio及管理员指定HTTP服务；不是直接HTTP假装MCP。HTTP仅允许HTTPS或本机HTTP；本机调用不继承代理。子进程环境过滤密钥。模拟草稿submitted=false，不执行真实售后。

## 上下文和状态

短期最多6条用户问题、128会话、30分钟；最近3条及相关旧问题用于消歧。SQLite长期记忆默认关闭，开启后最多128会话、64问题/会话、30天，清除会话同时删除持久记录。商家/品类变化重新隔离，不把模型旧答案写成事实。

历史字符预算6000，按50%去重、70%窗口、85%相关原话抽取的分级策略缩减，最终最多3条；不是128K上下文压缩。证据只做可逆元数据去重，正文与条件不删，进入规范校验前恢复。工具事实与政策证据分开序列化。

## 异常、完成状态与可观测性

- task_results逐项报告工具、订单上下文与政策任务；completion_status可为complete、partial、incomplete、needs_clarification。HTTP 200或一个任务成功均不等于整体成功。
- 工具失败不掩盖政策成功，政策失败也不抹去已查到的物流；未知事实明确保留。对纯政策服务错误继续使用原HTTP错误机制。
- 模型连接、限流、输出结构、证据版本、范围和本地依赖错误分类处理，附请求ID；不无限重试，不记录密钥或完整敏感请求。
- health只检查进程；ready检查配置和本机资源，不证明收费API在线。单进程受锁保护，繁忙429；无高并发与可用性SLA。

## 代码入口

| 职责 | 文件/目录 |
| --- | --- |
| 请求计划与政策子问题 | src/scope_rag/pipelines/request_plan.py |
| 图编排 | src/scope_rag/pipelines/graph_qa.py |
| 自适应检索与统一证据 | src/scope_rag/pipelines/adaptive_qa.py、qa.py |
| 条件例外关联 | src/scope_rag/retrieval/policy_relations.py及json |
| 上下文与持久记忆 | src/scope_rag/context.py、long_memory.py |
| 工具与MCP | src/scope_rag/tools/ |
| Skill与原生工具调用 | src/scope_rag/skills.py、generation/tool_calls.py、skills/ |

评测及已发现的共享时限、跨任务误判问题见[evaluation.md](evaluation.md)；历史开发与验证记录见[workflow-development.md](history/workflow-development.md)；当前配置见[deployment.md](deployment.md)。

## 动态证据选择

单轮检索后、证据组装前，evidence_selection.py使用交叉编码原始logit下限0及距最高分3的门限筛选种子；全部低分不再直接清空：保留第一候选供后续证据核验，标记低置信；不把logit当正确率。结构限定不再作为普通弱尾部删掉。多事项、比较问题回退到宽候选，多轮检索始终不缩窄累计候选。之后仍执行原文/范围/版本校验、必需父上下文及一跳例外闭包；低分例外也可以按已登记关系补回。候选不足不意味着语义已充分。

API通过SCOPE_RAG_DYNAMIC_EVIDENCE控制，默认1，设0后重启可回退。返回evidence_selection记录输入数、阈值、删除原因及最终证据/父上下文数量。外部阈值尚未校准，先作为本机开发策略。
