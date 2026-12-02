# Milvus单机开发部署

用途：导入420条候选政策向量，验证范围过滤和证据召回。尚未替换旧的在线问答入口。

## 部署和数据位置

- Docker Desktop使用WSL2/Linux容器。
- Milvus 3.0.5、PyMilvus 3.0.3；MinIO和etcd作为存储、元数据依赖。
- 端口只绑定本机：Milvus `127.0.0.1:19530`，健康检查 `127.0.0.1:9091`。
- 数据保存在Docker命名卷：`scope-rag_milvus-data`、`scope-rag_etcd-data`、`scope-rag_minio-data`，不写进项目目录。
- 这是本地开发部署；不代表已完成生产认证、备份恢复或高可用部署。

```powershell
docker compose -f deploy/milvus/compose.yaml up -d
docker compose -f deploy/milvus/compose.yaml ps
docker compose -f deploy/milvus/compose.yaml stop
```

配置基于官方v3.0.5发布资产，下载SHA256：
`e39a9bf367feab93c6c2d70f4aec3d64b16018e6bc64c9db475485499990a8e8`。
本项目调整：命名卷、项目内命名空间、本机端口绑定；配置固定版本，不使用latest。

来源：https://github.com/milvus-io/milvus/releases/tag/v3.0.5

## 可视化查看（Attu）

Attu固定版本`zilliz/attu:v3.0.0`，兼容现有Milvus 3.x；同一Compose网络内连接`standalone:19530`。

启动：`docker compose -f deploy/milvus/compose.yaml up -d attu`。
浏览器打开 http://127.0.0.1:3000 。Attu 3.0默认启用本地登录，首次访问会要求创建管理员，由使用者自行设置密码；这不是Docker、Milvus或云服务账号。保持默认鉴权，不关闭登录。
已通过`MILVUS_ADDRESS`预配置连接`standalone:19530`；若手动新建连接也使用这个地址（由Attu容器访问，不能填容器自己的localhost）。
数据库选择`default`，集合选择`scope_policy_candidates_cc80180ee5a1fb5c`，在数据查看页面浏览`text`、`chunk_id`、范围和`metadata`。集合名随候选快照变化，以导入命令输出为准。

Attu用于浏览和管理数据库，不会重新向量化，也不会自动审核政策。连接配置通过Docker命名卷`scope-rag_attu-data`持久化，不保存在项目里。管理端口只绑定本机，不对局域网开放。
官方说明：https://github.com/zilliztech/attu

## 输入、字段和索引

### DeepSeek V2问答

已提供生成适配器与离线模拟测试；用户已提供一次DeepSeek真实调用成功输出。该回答出现冗余及质量售后补充依据不直接的问题，后续收紧提示词并做生成回归，不把API成功当作答案质量通过。
`ask`默认采用混合召回+重排Top-5，再组装证据，最后调用官方`https://api.deepseek.com/chat/completions`。
默认型号`deepseek-flash`按当前官方文档配置，可用`--generation-model`或`DEEPSEEK_MODEL`覆盖；关闭思考模式，JSON输出，最多1024输出token，无自动重试。

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/milvus_policy.py ask "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --allow-candidates
```

脚本先读进程环境变量`DEEPSEEK_API_KEY`，没有配置时终端隐藏输入；不把Key放在命令行参数或文件，不自动加载.env。空证据不提示Key也不调用API。不要把Key粘贴到聊天或提交到仓库。

引用必须在正文与citations字段中一致，禁止不存在的E编号和直接引用P编号；来源链接从证据映射，不信任模型生成的网址。缺失必需上下文、未显式允许的候选、已知冲突与截断证据会阻断。API超时、限流、余额不足、空白JSON或输出截断都明确失败，不冒充正常答案。

生成输入检查完整系统提示、问题与证据的16000字符护栏，仍不是DeepSeek精确token计数。引用一致性不等于语义蕴含验证；输出保留development_only和有效性未确认说明。
官方协议：https://api-docs.deepseek.com/ ，JSON模式：https://api-docs.deepseek.com/guides/json_mode/

### 答案质量回归

新增`evaluation/answer-quality-cases.json`的3个助手整理待复核样例：轮胎安装后无理由退货、发货到店保管与预约期限、无依据的24小时退款承诺。每题附人工核对清单；这些是开发回归，不是独立测试集。

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/evaluate_answers.py --allow-candidates
```

默认3题，每题至多一次模型调用；用`--limit 1`可先只跑第一题。Key在首次需要调用时隐藏输入一次，仅保存在本次进程内。报告保存到`evaluation/reports/answer-quality.json`，包含问题、回答、来源和待核对项；没有自动准确率，也没有自动把review_status改为通过。

生成要求进一步限制无关补充：只问无理由退货时不额外保证质量售后，不能从否定规则反推肯定承诺，带发货到店等前提的条款不能泛化。输出checks明确区分引用编号一致性通过与claim_support未自动验证。

### V2证据包（未调用生成模型）

```powershell
.\.venv\Scripts\python.exe scripts/milvus_policy.py evidence "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --method rerank --top-k 5 --allow-candidates
```

输出保存到`evaluation/reports/evidence-preview.json`，包含证据、E编号、来源定位、必需父上下文、审核状态、跳过原因及供后续生成使用的context。
必需父上下文按ID去重，用P编号关联到E证据；缺失或跨来源立即报错。证据与必需条件作为一个整体检查预算，不截断正文。完整定位、哈希仍保留在返回包，context仅包含生成所需字段，避免把内部路径和哈希重复发给模型。

默认仅接受已准入条目；`--allow-candidates`可生成明确标记`development_only=true`的开发证据包，不修改审核状态。存在未解决冲突或该条文字截断时跳过，缺少明确范围时澄清，全部不可用时返回insufficient_evidence。来源级缺失警告保留，不误判为所有完整段落都被截断。

证据预算是BGE tokenizer参考3000 token与12000字符双限制，不是DeepSeek精确token数。后续生成适配器仍需检查完整请求；当前不自动判断语义充分性或政策有效性，不调用任何生成API，旧问答入口仍保持原链路。

输入：`data/vectors/policies_v2/{embeddings.npy,chunks.json,parents.json,manifest.json}`。
每条Milvus记录：`chunk_id`主键、512维`vector`、`text`、`source_id`、商家类型、品类、审核状态、准入布尔值、快照哈希、完整Chunk元数据JSON。
父上下文保留在本地向量包，通过元数据中的父ID引用；不额外生成父向量，当前检索不自动展开父上下文。

使用`FLAT + COSINE`精确检索，420条数据无需为了规模使用近似索引。后续引入HNSW时应与此基线比较召回和延迟。
集合名带完整向量清单哈希的前16位，不把更新快照覆盖进旧集合。同一快照用稳定主键upsert，可重复执行；导入后核对主键、正文和元数据。查询绑定本地当前快照，不静默混用旧数据。
切换新快照后旧集合仍保留；当前没有生产别名切换、自动清理旧集合或增量同步。

## 运行

在项目根目录执行；不需要API Key，不重新生成向量。

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/milvus_policy.py import
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
.\.venv\Scripts\python.exe scripts/milvus_policy.py search "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --allow-candidates
.\.venv\Scripts\python.exe scripts/milvus_policy.py smoke
```

`--allow-candidates`只用于开发验证，明确允许未审核候选参与检索。默认仍过滤`index_admission_approved == true`；当前没有准入批准记录，因此默认返回无合格证据，不会自动放宽。
商家类型和品类要求显式提供并精确匹配；未指定品类、mixed等范围不自动推断为适用于所有商品。这里尚未实现跨层通用规则合并和冲突裁决。

`smoke`检查：预期轮胎块是否进Top-3、与NumPy精确基线是否一致、审核过滤、空范围结果、重复检索一致性。报告：`evaluation/reports/milvus-smoke.json`。单条样例不代表完整召回率评测。

## 2026-11-25实际验证结果

### Cross-Encoder重排运行方式

模型采用官方`BAAI/bge-reranker-base`的固定修订ONNX文件，存放在项目外：`C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx`。下载脚本检查大小和官方LFS哈希，运行时再次检查本地清单；不运行远程模型代码。

```powershell
.\.venv\Scripts\python.exe scripts/download_reranker.py
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --method rerank
.\.venv\Scripts\python.exe scripts/milvus_policy.py search "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --method rerank --top-k 5 --allow-candidates
```

输入为问题与候选`retrieval_text`的文本对；Tokenizer成对编码，ONNX Runtime在CPU上运行Cross-Encoder，输出每条候选的相关性logit。这里不生成向量，不给查询加Embedding指令。只重排原混合召回的前10条，原范围、候选集合和审核过滤不变；输出保留RRF分数、各路排名及重排前排名，logit不是正确率。

默认批大小2、推理线程4，超过512 token明确报错，不静默截断。模型缺失或失败时明确报错，不伪装成已重排或偷偷降级为词法分数。结果报告为`evaluation/reports/retrieval-rerank.json`，此前纯向量和混合召回报告保留。

实际开发集结果（同一10题、相同前10候选，不改证据标注）：

| 指标 | 纯向量 | 混合召回 | 混合召回+重排 |
| --- | --- | --- | --- |
| 指定证据Hit@1 | 7/10 | 7/10 | 9/10 |
| 指定证据Hit@5 | 7/10 | 8/10 | 10/10 |
| 指定证据Hit@10 | 8/10 | 10/10 | 10/10 |

轮胎限制条款排名15→8→1；审核关闭流程连接从Top-10外→8→2。重排的Top-10集合与混合召回相同，Hit@10不提升是预期，不把重新排序说成找到了新证据。
100对实际输入最长218 token，无需截断。模型、输入文件哈希和重排前后排名保存在报告。此结果只支持当前开发集排序改善，不代表独立评测、政策正确性、生产性能或最终问答准确率。

### 混合召回开发对比

可选依赖：`pip install -e ".[hybrid]"`，固定jieba 0.42.1和rank-bm25 0.2.2。
在完全相同的商家、品类、审核条件下，BM25按正文分词建范围内索引，向量路仍使用Milvus；每路召回20条，RRF常数60，不直接相加BM25与余弦分数。返回各路原始分数、排名用于排查。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --method hybrid
.\.venv\Scripts\python.exe scripts/milvus_policy.py search "京东自营轮胎安装后还能无理由退货吗？" --seller-type self_operated --category automotive --method hybrid --allow-candidates
```

`evaluation/retrieval-cases.json`的10条助手标注开发样例：纯向量Hit@3=7/10、Hit@10=8/10；混合召回Hit@3=8/10、Hit@10=10/10。混合报告为`evaluation/reports/retrieval-hybrid.json`，基线报告保留。轮胎与流程图证据均从Top-10外进入第8名，仍未进Top-3。未接Cross-Encoder重排，不能把检索命中当作生成准确率，也不能据此宣称独立测试效果。

当前BM25为进程内索引，范围内按需缓存，重启后可从固定快照重建；不是Milvus原生全文检索。查询结果未缓存，避免混用范围。异常显式失败，不用词法降级掩盖模型或数据库错误。

420条候选数据导入成功，重复导入后仍为420条。逐条核对数据库中的向量、正文和元数据；范围过滤、默认审核过滤及NumPy基线一致性通过。

轮胎安装后的无理由退货问题：预期条款在范围内纯向量排序第15名，没有进入Top-3，因此效果检查保留失败，不作为已通过评测的检索系统。下一步应建立更多标注问题，对比关键词/向量混合召回和重排，不能靠调大Top-K就宣称问题解决。
