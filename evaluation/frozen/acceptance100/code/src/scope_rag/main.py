"""应用入口：请求定位、错误响应、生命周期与本机构建页面。"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from scope_rag.api.health import router
from scope_rag.api.policy import close_runtime
from scope_rag.api.policy import router as policy_router
from scope_rag.config import Settings

logger = logging.getLogger("scope_rag.api")


# 功能：应用退出时关闭已建立的Milvus连接，不在启动时强制加载大模型。
@asynccontextmanager
async def lifespan(application):
    try:
        yield
    finally:
        close_runtime()


# 功能：创建API和本地页面，保持错误信息脱敏并为每次请求提供定位编号。
def create_app() -> FastAPI:
    settings = Settings.from_env()
    application = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
    application.state.settings = settings
    application.include_router(router, prefix="/api/v1")
    application.include_router(policy_router, prefix="/api/v1")

    # 功能：生成服务端请求编号与耗时；日志不记录用户问题、正文或API Key。
    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid4().hex
        started = time.monotonic()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "request_failed id=%s type=%s", request.state.request_id, type(exc).__name__
            )
            response = JSONResponse(
                {
                    "detail": "服务发生内部错误，请使用请求编号定位",
                    "error_code": "internal_error",
                    "request_id": request.state.request_id,
                },
                status_code=500,
            )
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Elapsed-Ms"] = str(round((time.monotonic() - started) * 1000))
        return response

    # 功能：保留业务错误状态码，返回可定位但不含内部路径和密钥的错误。
    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = (exc.headers or {}).get("X-Error-Code", "request_failed")
        body = {
            "detail": exc.detail,
            "error_code": code,
            "request_id": getattr(request.state, "request_id", ""),
        }
        if getattr(exc, "safe_diagnostics", None):
            body["diagnostics"] = exc.safe_diagnostics
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    # 功能：输入校验失败时只返回字段与错误类型，不回显完整用户输入。
    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            {
                "detail": "请求字段不符合要求，请检查问题和检索范围",
                "error_code": "invalid_request",
                "request_id": getattr(request.state, "request_id", ""),
                "fields": [
                    {"field": ".".join(map(str, e["loc"])), "type": e["type"]} for e in exc.errors()
                ],
            },
            status_code=422,
        )

    frontend = Path(__file__).resolve().parents[2] / "frontend/dist"
    # main.py位于src/scope_rag，项目根目录为parents[2]。
    if (frontend / "assets").is_dir():
        application.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

    # 功能：直接提供已构建界面，避免把后端首页404误认为后端启动失败。
    @application.get("/", include_in_schema=False)
    def home():
        if not (frontend / "index.html").is_file():
            return JSONResponse(
                {"detail": "尚未构建界面，请先在frontend运行npm run build", "api_docs": "/docs"},
                status_code=503,
            )
        return FileResponse(frontend / "index.html")

    return application


app = create_app()
