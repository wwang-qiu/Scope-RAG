# 依赖与环境

所有安装命令在仓库根目录执行。以下是安装入口整理，没有卸载当前环境，也没有宣称已在全新机器复现。

| 文件 | 用途 | 包含OCR |
| --- | --- | --- |
| runtime.txt | FastAPI、DeepSeek、BGE、Milvus、混合检索、LangGraph、MCP | 否 |
| ingestion.txt | HTTPX、HTML/图片解析基础库及离线切分编码 | 否 |
| ocr.txt | PaddleOCR、PaddlePaddle与PaddleX，在独立环境运行 | 是 |
| dev.txt | 在线依赖、解析基础库、Ruff，运行完整unittest | 否 |
| constraints.txt | 已有Windows/Python 3.12环境中的直接依赖版本 | 不适用 |
| history/windows-full-20261204.txt | 拆分前完整已安装环境快照，供追溯 | 是 |

在线环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/runtime.txt
```

开发环境使用`requirements/dev.txt`；单独执行采集、解析、切分和编码可使用`requirements/ingestion.txt`。依赖文件中的可编辑项目路径`.`以当前仓库根目录为准，不要从requirements子目录运行安装。

OCR建议在项目外的独立Python 3.12环境安装`requirements/ocr.txt`，使用该环境的Python运行`scripts/batch_policy_images.py`（PP-StructureV3），必要时运行`scripts/diagnose_image_ocr.py`做文字识别诊断。`scripts/recognize_image_local.ps1`是Windows内置OCR备用入口，不使用Paddle解释器。权重仍保存在项目外；OCR产物回写到data。不要为了整理目录删除正在使用的.venv或node_modules；它们均已被Git忽略。

根目录`requirements-windows.txt`为旧命令兼容入口，现仅转向在线runtime。旧的全量安装含义已改变，需要OCR时明确选择ocr.txt。

constraints只锁定直接依赖，不是含哈希的全量传递依赖锁。Python/系统版本和依赖可用性仍需在新机器验证。模型、Docker服务与知识库数据不会由pip安装自动提供。

本轮已在现有环境执行`pip install --dry-run --no-index --no-build-isolation -r requirements/runtime.txt`，依赖均可由已安装包满足；未下载或实际安装包。
