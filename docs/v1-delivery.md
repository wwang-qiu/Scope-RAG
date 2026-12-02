# V1 复现与演示检查

## 交付范围

17篇政策，404个知识块、491条父上下文。191块准入，213块隔离。
默认演示是本机 FastAPI + React + Milvus + DeepSeek 单次政策问答。
退款冲突、范围未知和截断材料不因演示而放开。已删除的电脑流程图不恢复。

## 环境与资料

当前核验环境：Windows、Python 3.12.10。Python版本快照见根目录
`requirements-v1-windows.txt`；它记录本机依赖，不是跨平台锁文件。
前端用 `frontend/package-lock.json` 和 `npm ci`，Node要求见 package.json。

首次创建虚拟环境后执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-v1-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

本地资料包 `dist/scope-rag-v1-data.zip` 解压到项目根目录；包内
`v1-data-manifest.json` 记录逐文件哈希及主动排除的历史引用。
模型权重独立准备，默认在 `C:\Users\Public\ScopeRAGModels`。
资料包不含密钥、模型、虚拟环境、node_modules和数据库卷。
历史记录中出现被移除图片路径不表示该图片仍参与检索。

## 启动顺序

在 Scope-RAG 根目录运行：

```powershell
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

隐藏输入自己的 DeepSeek 密钥，保持终端运行，打开 http://127.0.0.1:8002/。
已有当前集合时可以直接 verify，不必重复 import。正常演示不需要5173。
端口占用先检查已有服务，不要重复启动。根目录404、空响应、依赖未就绪要先定位服务，不能当成模型答案。

## 演示顺序

1. 检查 `/api/v1/health` 与 `/api/v1/ready`；ready不调用收费模型。
2. 选择自营/汽车用品，问“轮胎安装后还能无理由退货吗？”；核对安装限制、详情页限定和引用。
3. 选择自营/电脑，问“出现质量问题办理退换修需要满足哪些条件？”；核对条件与可选检测路径。
4. 展开引用，比较答案、证据正文、来源链接；引用编号合法不代表语义一定正确。
5. 问已删除电脑流程图中的步骤，确认说明当前资料不足，而不是编造路径。

真实问答会产生API费用。不要在截图、日志、资料包或仓库中放密钥。

## 已核验与限制

本轮 Ruff通过、98项单元测试通过、pip check无冲突、npm ci与构建通过，
当前 Milvus 集合逐条一致性核验通过。当前机器验证不等于全新机器安装验证。
24题首轮验收保留失败原始记录；修正后6题开发复测不是独立测试准确率。
详见 `docs/v1-acceptance-report.md`。本轮建立本地Git检查点，具体提交号见 `git log -1 --oneline`；是否发布以远程仓库为准。
政策实时有效性、外部盲测和全新环境复现仍未验证。
