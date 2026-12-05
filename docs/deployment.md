# 本机部署与排错

更新日期：2026-12-05。已在现有Windows环境验证，尚未完成全新机器复现。正常网页由8002后端提供，5173仅用于前端开发。

## 准备环境与数据

在项目根目录运行，在线依赖使用requirements/runtime.txt，其他场景见[依赖说明](../requirements/README.md)；Node版本以frontend/package.json为准。需要Docker Desktop处于Linux容器模式。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/runtime.txt
```

仓库不含模型、完整语料、向量包、运行数据库与完整评测报告。准备与本地manifest一致的数据，不能将任意旧数据包直接当作当前快照。

```text
C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx\model_quantized.onnx
C:\Users\Public\ScopeRAGModels\bge-small-zh-v1.5-onnx\tokenizer.json
C:\Users\Public\ScopeRAGModels\bge-reranker-base-onnx\onnx\model.onnx
data/processed/<source>/<snapshot>/parsed/
data/processed/chunks/
data/vectors/policies/
```

两套模型还需各自配置与tokenizer配套文件。PP-StructureV3在独立解析环境运行，不要把下载权重放进Git仓库。离线流程针对全部17篇执行；恢复已有快照不需要重新OCR。

## 启动数据库、导入并验证

```powershell
docker compose -f deploy/milvus/compose.yaml up -d
docker compose -f deploy/milvus/compose.yaml ps
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts/milvus_policy.py import
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
```

当前集合scope_policy_candidates_64052ee03900df8f；以verify绑定的向量包为准。404行均存储，191默认准入，213隔离；491父上下文不是另一组向量。Attu打开http://127.0.0.1:3000，连接容器内standalone:19530，在default数据库查看。详见[数据库说明](../deploy/milvus/README.md)。

## 构建并启动网页

```powershell
cd frontend
npm ci
npm run build
cd ..
.\scripts\start_web_api.ps1
```

隐藏输入DeepSeek密钥，看到Uvicorn running后保持终端运行，访问http://127.0.0.1:8002/。默认单进程，不启用reload。修改Python代码后Ctrl+C再启动；只改前端需重新build并刷新页面。开发时可另开终端运行npm run dev，5173代理到8002。

## 配置和扩展

`.env.example`不是自动加载文件。PowerShell用`$env:变量名 = "值"`设置当前进程环境，密钥优先通过启动脚本隐藏输入。不要把真实密钥提交到Git。

| 环境变量 | 用途/默认值 |
| --- | --- |
| DEEPSEEK_API_KEY | 后端密钥；启动脚本可隐藏输入 |
| DEEPSEEK_MODEL | deepseek-flash |
| SCOPE_RAG_MODELS | C:\Users\Public\ScopeRAGModels，供API模型目录配置 |
| MILVUS_URI | http://127.0.0.1:19530，CLI另有显式--uri参数 |
| SCOPE_RAG_MEMORY_DB | 本地SQLite路径；默认data/runtime/memory.sqlite3，不设置空字符串 |
| SCOPE_RAG_MCP_URL | 可选管理员HTTP MCP地址；未设时使用stdio子进程 |
| SCOPE_RAG_APP_NAME / SCOPE_RAG_ENV | 应用名称和运行环境标记 |

网页选择LangGraph使用模拟业务。仅DEMO-1001（自营汽车用品轮胎，已安装）及DEMO-1002（自营电脑）；普通RAG不执行工具。Skill配置在skills/，每请求重载受控JSON，工具仍须代码注册。

默认stdio MCP自动启动；若要验证HTTP传输，另开项目终端：

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m scope_rag.tools.mcp_server --http --port 8004
```

再为后端进程设置`SCOPE_RAG_MCP_URL=http://127.0.0.1:8004/mcp`后启动。HTTP仅支持HTTPS或本机HTTP，禁止URL内嵌凭据；不提供公网业务认证。长期记忆需页面主动开启，默认关闭；清除会话删除该持久历史。SQLite是本机存储，不等于多租户记忆系统。

## 验证顺序

1. 浏览器或Invoke-RestMethod访问/api/v1/health，再查看/api/v1/ready。ready不实时请求DeepSeek，不能替代一次真实问答。
2. 执行milvus_policy.py verify确认数据与向量对应；在默认关闭待审核候选的情况下问轮胎安装规则并展开引用。
3. 询问已移除电脑流程图应返回本地证据不足，不能声称官方图不存在步骤。
4. LangGraph查询模拟订单，再测试物流与政策混合任务，检查task_results和completion_status，不能只看200。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe scripts/evaluate_policy_relations.py
```

最近代码验证170项测试、Ruff和前端构建通过。真实模型脚本会产生费用，并可能写报告；运行前看脚本参数与报告覆盖策略，不把原始失败报告重写成成功。评测口径见[evaluation.md](evaluation.md)。

## 故障定位

| 现象 | 先做什么 |
| --- | --- |
| 找不到start_web_api.ps1 | Set-Location到项目根目录，不能从C:\Users\用户名直接运行相对路径 |
| 8002端口占用10048 | Get-NetTCPConnection -LocalPort 8002 -State Listen查看监听；确认旧后端所属终端，不盲目结束未知进程 |
| ERR_CONNECTION_REFUSED | 检查上述监听与后端末尾日志；表示无可用连接，不能仅凭截图判断退出原因。若脚本自动返回，记录最后错误和$LASTEXITCODE |
| 首页404但health成功 | 确认运行的是本项目API，frontend/dist存在且已build；404与端口拒绝不是同一故障 |
| ready失败 | 按返回分类检查密钥配置、模型路径、向量包、Docker与集合；不要先反复请求收费模型 |
| 模型429、连接失败或输出校验失败 | 保留请求ID、阶段与错误类型；有限输出修正不处理网络限流，不无限重试 |
| MCP本机连接失败 | 确认8004和/mcp、传输选择、后端环境；stdio不需要手工启动HTTP服务 |
| 回答范围不对/任务部分完成 | 检查商家品类、候选开关、request_plan、订单事实、task_results及本轮E证据 |

近期8002曾停止监听，根因尚未确认；本次只同步文档，不声称已经完成长期稳定性修复。

动态证据选择默认启用。需要回退时在启动终端设置`$env:SCOPE_RAG_DYNAMIC_EVIDENCE = "0"`再启动；`.env.example`仍不会自动加载。`scripts/history/evaluate_dynamic_evidence.py`使用evaluation/evidence-selection-cases.json执行固定种子与动态种子的离线对照，生成时间戳报告，不调用收费模型。
