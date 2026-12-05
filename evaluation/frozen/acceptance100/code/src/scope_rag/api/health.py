"""存活与本机依赖预检，不调用收费模型，也不在探针里加载ONNX。"""

import os
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()


# 功能：只报告API进程存活；回答能力由独立ready接口检查。
@router.get("/health")
def health():
    return {"status": "ok", "readiness_endpoint": "/api/v1/ready"}


# 功能：检查密钥是否配置、本地模型文件和当前数据库快照，不发送生成请求。
def inspect_dependencies(root):
    checks = {}
    checks["generation_key_configured"] = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    models = Path(os.getenv("SCOPE_RAG_MODELS", r"C:\Users\Public\ScopeRAGModels"))
    for name in ("bge-small-zh-v1.5-onnx", "bge-reranker-base-onnx"):
        folder = models / name
        checks[name] = (folder / "model_manifest.json").is_file() and any(folder.rglob("*.onnx"))
    client = None
    collection = None
    try:
        from pymilvus import MilvusClient

        from scope_rag.retrieval.milvus_store import PolicyBundle

        bundle = PolicyBundle(root, root / "data/vectors/policies")
        checks["snapshot_integrity"] = True
        checks["admitted_evidence_available"] = any(
            c["index_admission_approved"] for c in bundle.chunks
        )
        collection = bundle.collection
        client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"), timeout=3)
        checks["milvus_snapshot_available"] = client.has_collection(collection, timeout=3)
    except Exception:
        checks.setdefault("snapshot_integrity", False)
        checks.setdefault("admitted_evidence_available", False)
        checks["milvus_snapshot_available"] = False
    finally:
        if client is not None:
            client.close()
    return {
        "ready": all(checks.values()),
        "dependencies": checks,
        "collection": collection,
        "generation_api_probed": False,
        "models_warmed": False,
        "note": "本机依赖预检；不代表外部模型服务可用、完整索引一致性或答案质量已通过。",
    }


# 功能：以200或503表示本机问答依赖是否具备，保持存活检查独立。
@router.get("/ready")
def readiness():
    root = Path(__file__).resolve().parents[3]
    result = inspect_dependencies(root)
    return JSONResponse(result, status_code=200 if result["ready"] else 503)
