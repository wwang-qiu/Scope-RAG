"""网页问答接口，复用现有 V2 检索和证据生成流程。"""

import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger("scope_rag.api")
router = APIRouter()
_lock = Lock()
_runtime = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    seller_type: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    allow_candidates: bool = False


# 功能：首次问答加载模型和数据库连接，后续请求复用，避免重复加载。
def get_runtime():
    global _runtime
    if _runtime is None:
        from scope_rag.retrieval.embedding import BgeEncoder
        from scope_rag.retrieval.hybrid import HybridPolicySearch
        from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle
        from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

        root = Path(__file__).resolve().parents[3]
        models = Path(os.getenv("SCOPE_RAG_MODELS", r"C:\Users\Public\ScopeRAGModels"))
        store = MilvusPolicyStore(
            PolicyBundle(root, root / "data/vectors/policies_v2"),
            os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        )
        try:
            encoder = BgeEncoder(models / "bge-small-zh-v1.5-onnx")
            search = RerankedPolicySearch(
                HybridPolicySearch(store), BgeCrossEncoder(models / "bge-reranker-base-onnx")
            )
        except Exception:
            store.client.close()
            raise
        _runtime = root, store, encoder, search
    return _runtime


# 功能：串行执行完整问答，保持审核隔离，将服务故障转换为安全的接口错误。
@router.post("/ask")
def ask(request: AskRequest, http_request: Request):
    if not request.question.strip():
        raise HTTPException(422, "请输入问题")
    if not _lock.acquire(blocking=False):
        raise HTTPException(429, "上一条问题仍在处理中，请稍后重试")
    stage = "runtime"
    client = None
    try:
        from scope_rag.generation.deepseek import DeepSeekClient
        from scope_rag.generation.evidence_v2 import assemble_policy_evidence
        from scope_rag.pipelines.qa_v2 import answer_from_evidence, flowchart_unavailable

        root, store, encoder, search = get_runtime()
        stage = "retrieval"
        result = search.search(
            request.question,
            encoder,
            request.seller_type,
            request.category,
            5,
            request.allow_candidates,
        )
        stage = "evidence"
        package = assemble_policy_evidence(
            result,
            store.bundle,
            root,
            seller_type=request.seller_type,
            category=request.category,
            allow_candidates=request.allow_candidates,
            count_tokens=lambda text: len(encoder.tokenizer.encode(text).ids),
        )
        client = None
        if package.get("evidence") and not flowchart_unavailable(request.question, package):
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not key:
                raise HTTPException(503, "后端尚未配置 DEEPSEEK_API_KEY，请在启动终端中设置")
            client = DeepSeekClient(key, model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
        stage = "generation"
        return answer_from_evidence(
            request.question, package, client, allow_candidates=request.allow_candidates
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "qa_failed id=%s stage=%s type=%s",
            getattr(http_request.state, "request_id", ""),
            stage,
            type(exc).__name__,
        )
        code = {
            "runtime": "runtime_unavailable",
            "retrieval": "retrieval_failed",
            "evidence": "evidence_validation_failed",
            "generation": "generation_failed",
        }[stage]
        message = {
            "runtime": "模型或知识库尚未就绪，请检查服务状态",
            "retrieval": "知识库检索未完成，请检查Milvus连接",
            "evidence": "证据版本或完整性检查未通过，请重新核对知识库",
            "generation": "模型调用或回答校验未通过，请稍后单次重试",
        }[stage]
        if stage == "generation":
            from scope_rag.generation.errors import generation_error

            code, message = generation_error(exc)
        error = HTTPException(
            502 if stage == "generation" else 503, message, headers={"X-Error-Code": code}
        )
        if stage == "generation":
            error.safe_diagnostics = {
                "exception_type": type(exc).__name__,
                **(getattr(client, "last_diagnostics", {}) if client is not None else {}),
                "reported_usage": getattr(client, "last_usage", {}) if client is not None else {},
                "usage_complete": False,
            }
        raise error from None
    finally:
        _lock.release()


# 功能：服务退出时释放单进程共享数据库连接，保持关闭操作可重复调用。
def close_runtime():
    global _runtime
    with _lock:
        previous, _runtime = _runtime, None
        if previous is not None:
            previous[1].client.close()
