# Scope-RAG 本机问答界面

借鉴参考项目 React、TypeScript、Vite 的前后端分离方式，页面与接口按本项目证据链重新实现。

后端在项目根目录启动（保持 Milvus 已启动）：

```powershell
$env:PYTHONPATH = "$PWD\src"
$secret = Read-Host 'DeepSeek API Key' -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
.\.venv\Scripts\python.exe -m uvicorn scope_rag.main:app --host 127.0.0.1 --port 8002
```

另开终端：

```powershell
cd frontend
npm ci
npm run dev
```

访问 http://127.0.0.1:5173 。人工审核已完成，191块满足本地快照准入；正常测试保持“使用待审核材料”关闭，213块仍因范围、冲突或截断隔离。

数据流：浏览器 POST /api/v1/ask → 范围过滤 → BGE + BM25 → RRF → 重排 → 证据组装 → DeepSeek → 引用校验 → 答案及来源。API Key 仅在后端环境变量中读取，不能使用 VITE_ 前缀存放密钥。

首次请求需要加载模型，可能较慢。本机单进程一次处理一条请求；支持短期用户问题消歧，不支持流式输出或跨设备持久记忆。页面提供自动、单轮、多轮策略，显示实际检索过程；范围改变或新建问答会清除上下文。

构建检查：`npm run build`。开发服务器代理到本机 8002，不需要开放跨域访问。只绑定本机，尚未增加面向公网的鉴权、用户隔离和限流。

也可在项目根目录运行 `.\scripts\start_web_api.ps1`，隐藏输入密钥后启动后端。若 8002 已占用，先停止此前启动的后端。

生成检查：除引用编号外，还检查详情页限定、确定否定与无法确认的矛盾，以及安装/激活/拆封/使用等常见条件是否出现在句内引用证据中。这是有限规则，并不等于完整语义验证。命中规则时最多请求模型修正一次，仍不通过则停止；网络故障不因此自动重试，调用量累计两次使用量。
默认使用稳定单进程；需要自动重载时显式运行 scripts/start_web_api.ps1 -Reload，仅监视src目录。

正式本机演示：先 npm run build，再在项目根目录运行 scripts/start_web_api.ps1，访问 http://127.0.0.1:8002/ 。前端开发时才需要另外启动5173。状态接口见 /api/v1/health 和 /api/v1/ready；后者只做本机预检，不调用收费模型。

电脑流程图已移除。此范围内的明确流程图问题会在调用模型前返回证据不足；保留的正文问题仍走正常生成流程。回归脚本已支持 --endpoint，默认直接访问8002，不依赖5173。



支持范围清单见 ../docs/supported-scope.md；第三方软件电脑办公可在品类下拉框选择，仅用于第三方商家。

API新增strategy、max_retrieval_rounds、session_id；客户端不保存API密钥。控制评估与改写产生额外模型调用，界面显示总次数。政策证据仍由后端重新检索。
