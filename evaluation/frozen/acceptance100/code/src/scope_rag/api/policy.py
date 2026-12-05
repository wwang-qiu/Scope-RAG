"""网页问答接口，复用现有 全量检索和证据生成流程。"""

import logging
import os
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from scope_rag.memory import SessionStore

logger = logging.getLogger("scope_rag.api")
router = APIRouter()
_lock = Lock()
_runtime = None
_sessions = SessionStore()
_long_memory = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    seller_type: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=128)
    allow_candidates: bool = False
    strategy: Literal["auto", "single", "multi"] = "auto"
    max_retrieval_rounds: int = Field(default=3, ge=1, le=3)
    session_id: UUID | None = None
    workflow: Literal["adaptive", "langgraph"] = "langgraph"
    tool_backend: Literal["local", "mcp"] = "local"
    skill: str = Field(default="auto", max_length=40, pattern=r"^[a-z_]+$")
    long_term_memory: bool = False


# 功能：用户开启长期记忆后才建立本地数据库；删除操作可读取重启前存在的库。
def get_long_memory(create=True):
    global _long_memory
    from scope_rag.long_memory import LongTermMemory

    root = Path(__file__).resolve().parents[3]
    path = Path(os.getenv("SCOPE_RAG_MEMORY_DB", str(root / "data/runtime/memory.sqlite3")))
    if _long_memory is None and (create or path.exists()):
        _long_memory = LongTermMemory(path)
    return _long_memory


# 功能：首次问答加载模型和数据库连接，后续请求复用，避免重复加载。
def get_runtime():
    global _runtime
    if _runtime is None:
        from scope_rag.retrieval.contextual import ContextualPolicySearch
        from scope_rag.retrieval.embedding import BgeEncoder
        from scope_rag.retrieval.hybrid import HybridPolicySearch
        from scope_rag.retrieval.milvus_store import MilvusPolicyStore, PolicyBundle
        from scope_rag.retrieval.reranker import BgeCrossEncoder, RerankedPolicySearch

        root = Path(__file__).resolve().parents[3]
        models = Path(os.getenv("SCOPE_RAG_MODELS", r"C:\Users\Public\ScopeRAGModels"))
        store = MilvusPolicyStore(
            PolicyBundle(root, root / "data/vectors/policies"),
            os.getenv("MILVUS_URI", "http://127.0.0.1:19530"),
        )
        try:
            encoder = BgeEncoder(models / "bge-small-zh-v1.5-onnx")
            search = ContextualPolicySearch(
                RerankedPolicySearch(
                    HybridPolicySearch(store),
                    BgeCrossEncoder(models / "bge-reranker-base-onnx"),
                    candidate_k=20,
                )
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
        from scope_rag.pipelines.adaptive_qa import AdaptivePolicyQA

        # 功能：把各阶段错误归类沿用现有脱敏响应，不记录用户会话内容。
        def phase(value):
            nonlocal stage
            stage = value

        # 功能：仅需模型调用时读取进程密钥，直接交流不依赖生成服务。
        def model():
            nonlocal client
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not key:
                raise HTTPException(503, "后端尚未配置 DEEPSEEK_API_KEY，请在启动终端中设置")
            client = DeepSeekClient(key, model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
            return client

        sid, history = _sessions.open(
            str(request.session_id) if request.session_id else None,
            (request.seller_type, request.category, request.allow_candidates),
        )
        memory_info = {"enabled": request.long_term_memory, "matched": False}
        if request.long_term_memory:
            saved, memory_info = get_long_memory().recall(
                sid,
                (request.seller_type, request.category, request.allow_candidates),
                request.question,
            )
            history = list(dict.fromkeys([*saved, *history]))
        from scope_rag.context import ContextManager

        history, compression = ContextManager().prepare(request.question, history)
        pipeline = AdaptivePolicyQA(
            get_runtime,
            model,
            phase,
            dynamic_evidence=os.getenv("SCOPE_RAG_DYNAMIC_EVIDENCE", "1") == "1",
        )
        if request.workflow == "langgraph":
            from scope_rag.pipelines.graph_qa import GraphPolicyQA

            pipeline = GraphPolicyQA(
                Path(__file__).resolve().parents[3],
                pipeline,
                model,
                request.tool_backend,
                request.skill,
            )
        result = pipeline.run(
            request.question,
            request.seller_type,
            request.category,
            requested=request.strategy,
            history=history,
            allow_candidates=request.allow_candidates,
            max_hops=request.max_retrieval_rounds,
        )
        result["session_id"] = sid
        result["long_term_memory"] = memory_info
        result["context_compression"] = compression
        if result["status"] != "needs_clarification" and result["strategy"] != "direct":
            remembered = result.get("effective_question", request.question)
            _sessions.remember(sid, remembered)
            if request.long_term_memory:
                get_long_memory().remember(
                    sid,
                    (request.seller_type, request.category, request.allow_candidates),
                    remembered,
                )
        return result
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
        _sessions.clear()
        previous, _runtime = _runtime, None
        if previous is not None:
            previous[1].client.close()


# 功能：清除本机会话，已有答案展示可保留，后续请求不再继承其上下文。
@router.delete("/sessions/{session_id}")
def clear_session(session_id: UUID):
    with _lock:
        _sessions.forget(str(session_id))
        durable = get_long_memory(create=False)
        if durable is not None:
            durable.forget(str(session_id))
    return {"status": "cleared"}


# 功能：列出项目本地可热加载的Skill，不允许HTTP上传或执行未知扩展。
@router.get("/skills")
def skill_catalog():
    from scope_rag.skills import load_skills

    return {
        "skills": [
            s.model_dump() for s in load_skills(Path(__file__).resolve().parents[3] / "skills")
        ],
        "demo_tools_only": True,
    }
