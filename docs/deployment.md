# 复现与演示检查

## 交付范围

17篇政策，404个知识块、491条父上下文。191块准入，213块隔离。
默认演示是本机 FastAPI + React + Milvus + DeepSeek 单次政策问答。
退款冲突、范围未知和截断材料不因演示而放开。已删除的电脑流程图不恢复。

## 环境与资料

当前核验环境：Windows、Python 3.12.10。Python版本快照见根目录
`requirements-windows.txt`；它记录本机依赖，不是跨平台锁文件。
前端用 `frontend/package-lock.json` 和 `npm ci`，Node要求见 package.json。

在已安装Python的项目根目录创建虚拟环境并安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

本地资料包 `dist/scope-rag-data.zip` 解压到项目根目录；包内
`data-manifest.json` 记录逐文件哈希及主动排除的历史引用。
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

当前 Ruff通过、96项单元测试通过、pip check无冲突、npm ci与构建通过，
当前 Milvus 集合逐条一致性核验通过。当前机器验证不等于全新机器安装验证。
24题首轮验收保留失败原始记录；修正后6题开发复测不是独立测试准确率。
详见 `docs/evaluation.md`。本轮建立本地Git检查点，具体提交号见 `git log -1 --oneline`；是否发布以远程仓库为准。
政策实时有效性、外部盲测和全新环境复现仍未验证。

## 模型与资料前置检查

默认模型根目录含`bge-small-zh-v1.5-onnx`和`bge-reranker-base-onnx`，每个目录须有本项目编码器认可的manifest、tokenizer和对应ONNX文件，不能只建一个空文件夹。网页后端可通过进程环境变量`SCOPE_RAG_MODELS`修改根目录；Milvus地址用`MILVUS_URI`。CLI另用`--model-dir`/`--reranker-dir`，不要以为网页环境变量自动改变所有脚本。

资料包是本地产物，未发布到GitHub。已有完整资料环境可运行`python scripts/package_data.py`重新打包；只有代码的机器无法凭该命令凭空恢复资料。解压前核对包来源和SHA256，包内manifest记录各成员哈希。PP-StructureV3在独立解析环境，运行已构建知识库不需要重新下载OCR模型。

## 常见启动问题

| 现象 | 检查顺序 |
| --- | --- |
| 找不到start_web_api.ps1 | 先cd到Scope-RAG根目录，不是在用户主目录运行相对路径 |
| 网页无法连接 | 检查8002是否监听、启动终端是否仍在；关闭终端会停止服务 |
| 10048端口占用 | 查看8002所属进程，优先复用已运行服务，不盲目结束其他程序 |
| 首页404或无页面 | 核对启动的是否本项目API；执行前端npm ci与npm run build后再启动 |
| ready=false | 按返回的依赖项逐一核对模型、快照、密钥配置、Milvus集合 |
| 模型接口429/超时 | 查看脱敏错误码与请求ID，检查服务商限制；不自动无限重试 |
| 明明有资料却拒答 | 先查商家/品类和审核准入，再看检索证据；不要直接勾选候选掩盖问题 |

## 本机检查命令

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check src scripts tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe scripts/milvus_policy.py verify
```

这些检查不请求生成模型。真实问答和HTTP评测需要后端密钥并可能收费；首次验收脚本拒绝覆盖原始报告。要再次评测，先检查脚本参数与报告策略，不能为了得到漂亮结果删除首轮失败记录。

## 当前统一目录

```text
data/raw/<source>/<snapshot>/                  原始网页、图片与采集记录
data/processed/<source>/<snapshot>/parsed/     body.md、structure.json、parse.json、图片校订结果
data/processed/chunks/                        全量知识块、父上下文、清单和预览
data/vectors/policies/                        全量向量及对应知识块、父上下文、清单
```

不再保留汽车小样本本地索引和独立智谱问答入口。统一问答用网页或`scripts/milvus_policy.py ask`，结构解析用`scripts/parse_policy.py --source <source_id>`，正文含图时显式传`--allow-images`。解析已审核材料会影响审核绑定，不要为了启动网页重复覆盖解析结果。

2026-12-02目录迁移只改变路径、关联元数据和模块名称，404个块的ID、正文、检索文本、准入结果及向量内容保持一致；人工审核绑定已校验。路径改变会导致清单哈希与Milvus快照集合名称变化。原始24题报告仍绑定旧快照并保留原样，不能把旧报告直接称为新快照的完整问答评测。

当前默认目录没有版本后缀；JSON中的schema_version仍是格式校验字段，接口/api/v1仍是API协议版本，不应当作旧样本删除。迁移后保留80项当前链路测试，旧入口18项测试随旧代码移除，不能说当前仍运行98项。

统一迁移核验记录：`evaluation/reports/repository-unification.json`。已验证全部Milvus正文/元数据/向量对应关系、汽车和电脑两道实际检索证据、首页200及已删除流程图零调用拒答。此次不含收费模型生成复测，浏览器已运行的旧后端需重启才能加载新模块和目录。

## 自适应模式运行

后端源码升级后重启start_web_api.ps1，前端重新npm run build。控制评估增加模型调用，适合先单轮验证，再测多轮；不启用候选材料。`python scripts/evaluate_adaptive.py`会通过已启动后端执行5道真实模型开发题并收费，逐次保存报告、不自动重试。CLI ask现在请求8002 API，不再单独读取模型密钥；用返回的session_id和--session-id继续追问。

## 自适应真实模型复测结果

五道开发请求均HTTP 200：直接交流0次模型调用；单轮1轮检索；证据缺少金额的多轮问题实际检索3轮并保留不足结论；追问使用本次会话消歧；已删除流程图零模型调用拒答。初次追问出现回答状态与证据不足措辞不一致，原结果保留。新增状态检查后，定向重跑原问题与追问，两题均HTTP 200，复测未再出现该矛盾。

实际结果见`evaluation/reports/adaptive-live-20261202T103745358335Z.json`和`evaluation/reports/adaptive-followup-20261202T105052880386Z.json`。定向复测共4次模型调用，原问题使用1次受限修正；上述是已知开发题的助手核对，不代表独立准确率或所有措辞都已充分优化。
