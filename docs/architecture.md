# Scope-RAG 系统流程与实现

更新：2026-12-02。本文按17篇政策的统一处理流程说明离线建库与在线问答，使用当前网页/Milvus/DeepSeek链路。

## 离线建库

| 阶段 | 输入 → 输出 | 工具与代码 |
| --- | --- | --- |
| 采集 | 人工选择URL清单 → 原始HTML、图片、采集记录 | httpx，`scripts/collect_policy.py`、`src/scope_rag/ingestion/` |
| 解析 | 原始HTML与图片 → body.md、structure.json、parse.json及图片结构结果 | BeautifulSoup、PaddleOCR/PP-StructureV3、人工校订；`src/scope_rag/ingestion/` |
| 标准化与审核 | 各文档解析结果 → materials-manifest.json、审核确认与冲突记录 | 文件哈希、适用范围、原图核对；审核绑定快照 |
| 结构切分 | structure.json、图片校订结构 → chunks/chunks.json、parents.json、manifest.json、preview.md | `ingestion/policy_chunks.py`；章节上下文、表格逻辑行、明确流程边 |
| 向量化 | 知识块检索文本 → policies/embeddings.npy及对应chunks/parents/manifest | `retrieval/embedding.py`，tokenizers、BGE-small-zh-v1.5、ONNX Runtime、NumPy |
| 准入与入库 | 快照、审核、范围与冲突 → 带准入标记的Milvus集合 | `ingestion/admission.py`、`retrieval/milvus_store.py` |

body.md供人阅读；structure.json供程序保留block类型、标题层级、图片引用和位置；parse.json记录解析状态。切分不把HTML标签当普通正文按字符硬切。表格展开跨行/跨列关系后为逻辑行附表头、条件；图片沿校订结果路径读取，流程按确认的边组织。无法确认的条件不补写。

切分采用结构优先、长度兜底：当前字符窗500、重叠60，token预算480；不是基于embedding相似度寻找断点的语义切分。父上下文独立保存，通过ID关联，不等于把所有父记录都向量化。

BGE使用CLS、L2归一化，输出404×512 float32向量，逐行对应chunk_id。问题和材料使用相同模型与预处理，query指令按编码实现添加。更换模型或检索文本时必须重新构建并检查版本，不按旧行号盲目拼接。

当前17篇、404块、491条父上下文；191块准入、213块隔离。人工审核完成不等于每块都准入，也不代表政策实时有效。已移除电脑问题流程图及16块，不恢复它的路径。

## 在线问答

```mermaid
flowchart TD
    Q[问题与会话ID] --> R[规则路由 / 追问消歧]
    R -->|白名单交流| D[固定直接回复 零检索]
    R -->|单轮| S[固定范围 混合召回 重排]
    R -->|多条件| M[检索并合并候选]
    M --> G[规范证据组装与模型充分性评估]
    G -->|不足且未到3轮| W[改写补充查询]
    W --> M
    G -->|充足或达到停止条件| E[有界证据包]
    S --> E
    E --> A[生成与引用 条件检查]
    A -->|失败| C[最多一次答案修正]
    C --> F[再次检查 仍失败返回错误]
    A --> O[答案 引用 检索轨迹 用量]
```


调用入口：`api/policy.py`；检索在`retrieval/`，证据组装在`generation/evidence.py`，问答编排在`pipelines/qa.py`，模型适配在`generation/deepseek.py`，有限内容规则在`generation/answer_checks.py`。当前编排入口为`pipelines/adaptive_qa.py`，旧`pipelines/qa.py`只负责证据后的生成与修正。`retrieval/adaptive.py`做规则路由，`retrieval/self_rag.py`做有界循环，`generation/planning.py`定义评估与消歧Schema，`memory.py`保存有界用户历史。

商家、品类来自页面选择，系统尚不自动解决“下拉框汽车、问题电脑”的冲突。未知范围不放开，第三方七天无理由通用来源显式登记。单轮前5、多轮合并重排后上限10条是当前配置，不表示任意问题都能覆盖；父上下文补齐仍受预算约束。证据预算以BGE tokenizer作为参考，并非DeepSeek tokenizer的精确计数；不能声称已精确计算生成模型上下文长度。

Milvus用FLAT/COSINE，小规模精确搜索，不宣称ANN性能优势。BM25按同一准入范围工作，RRF融合名次而非直接相加不同量纲分数，重排分数不等于回答正确概率。

## 证据与异常

| 情况 | 当前处理与限制 |
| --- | --- |
| 原图缺字、合并格不清 | 原图校订、保留关系；无法确认内容隔离或按项目范围移除 |
| 资料变更 | 哈希与快照不符则停止使用；重新解析、审核并构建，不默默复用旧证据 |
| 全范围无可用流程边且显式问流程图 | 程序直接说明本地无可用资料，generation_calls=0，不推断官方原图 |
| 其他证据不足 | 可进入模型的结构化不足回答；不能把所有拒答都说成零调用 |
| 模型超时、认证、结构或引用错误 | 脱敏错误码和请求ID；不冒充正常答案、不无限重试 |
| 引用合法但结论越界 | 少量条件规则检查，最多一次内容修正；不是完整语义验证 |
| 并发请求 | 本机串行保护，忙时返回429；不声称高并发能力 |

密钥仅后端进程持有；健康接口检查进程，就绪接口检查配置、模型文件、快照与集合存在，不调用外部模型也不预热权重。首次问答可能包含加载开销。来源通过chunk_id→locator/block/位置→解析原文和官方URL追溯。

评测与复现见 [验收报告](evaluation.md)、[交付说明](deployment.md)。

## 多轮检索的停止条件与状态

最多3轮，每轮至多一个新的查询，候选按chunk_id去重，使用原问题重新排序。评估看到的是已经组装且通过范围、哈希、准入检查的证据，不是任意召回全文。新证据也必须携带父上下文，不能为了补答案放开213条隔离材料。

充分性评估输出relevant/sufficient/missing_aspect/queries。足够则提前结束；查询重复、无新候选或达到上限仍不充足时，整体答案只能为insufficient_evidence或needs_clarification，可分句引用已知事实。控制JSON格式错误或调用失败视为生成服务错误，不伪装成已找到答案。

直接交流不调用模型，仅限精确白名单。自动模式由规则识别多条件问题；没有复制参考项目的工具Agent分支。控制调用最多512输出token、30秒；答案最多1024输出token、90秒；不存在自动网络重试。最坏包含一次消歧、3次评估及2次答案请求，最多6次模型调用，不代表每次都会用满。

## 会话数据流

API接受可选session_id、strategy(auto/single/multi)和max_retrieval_rounds(1至3)。返回effective_question、memory_used、strategy、retrieval_rounds、trace、llm_calls、generation_calls及用量。generation_calls仅统计答案及修正；llm_calls包含消歧和充分性评估。usage汇总已报告的模型用量，缺报用usage_complete=false标记，不当平台完整账单。

会话只保存最多6个已消歧的用户问题，用最近3条消解追问；不保存助手答案作为事实，不把历史引用直接搬进本轮。商家/品类/候选开关改变或DELETE /api/v1/sessions/{session_id}会清除历史。服务重启清空全部会话，30分钟过期，容量128，只有本机内存，不是跨设备长记忆。
