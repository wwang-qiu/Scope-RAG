"""离线评测公共设施：精确参考检索、收费评审客户端、互斥锁和历史输入核验。"""

import hashlib
import json
import os
from contextlib import contextmanager

import httpx

from scope_rag.generation.deepseek import DeepSeekClient
from scope_rag.retrieval.milvus_store import scope_filter
from scope_rag.retrieval.scope_rules import scope_matches


class ExactReferenceStore:
    # 功能：加载同一已验证向量快照，供无Milvus环境下的离线算法对照。
    def __init__(self, bundle):
        self.bundle, self.collection = bundle, bundle.collection
        self.cache = {}

    # 功能：复用相同查询向量，按与服务一致的范围准入过滤做精确余弦排名。
    def search(self, question, encoder, seller_type, category, top_k=5, allow_candidates=False):
        if encoder.manifest != self.bundle.manifest["model"]:
            raise ValueError("编码模型与知识库不一致")
        if question not in self.cache:
            self.cache[question] = encoder.encode([question], is_query=True)[0]
        rows = [
            i
            for i, c in enumerate(self.bundle.chunks)
            if scope_matches(c, seller_type, category)
            and (allow_candidates or c["index_admission_approved"])
        ]
        scores = self.bundle.vectors[rows] @ self.cache[question] if rows else []
        ordered = sorted(zip(rows, scores, strict=True), key=lambda p: (-float(p[1]), p[0]))
        return {
            "collection": self.collection,
            "filter": scope_filter(seller_type, category),
            "hits": [
                {
                    **self.bundle.chunks[i],
                    "rank": rank,
                    "score": float(score),
                    "score_type": "cosine",
                }
                for rank, (i, score) in enumerate(ordered[:top_k], 1)
            ],
        }


class JudgeClient(DeepSeekClient):
    # 功能：评审独立限制输出2048 token，完整校验结束原因；无网络重试、不保存密钥/原始失败文本。
    def _request_content(self, messages, *, task, revision=False):
        if len(json.dumps(messages, ensure_ascii=False)) > 24000:
            raise ValueError("评审输入超过字符护栏")
        self.call_count += 1
        self.last_diagnostics = {"task": "quality", "stage": "judge_transport"}
        with httpx.Client(timeout=httpx.Timeout(120, connect=10), transport=self.transport) as http:
            response = http.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": "Bearer " + self._api_key},
                json={
                    "model": self.model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                    "thinking": {"type": "disabled"},
                    "max_tokens": 2048,
                    "stream": False,
                },
            )
        self.last_diagnostics["http_status"] = response.status_code
        response.raise_for_status()
        payload = response.json()
        choice = payload["choices"][0]
        self.last_diagnostics["finish_reason"] = choice.get("finish_reason")
        usage = payload.get("usage", {})
        self.last_usage = {
            k: v
            for k, v in usage.items()
            if k in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and type(v) is int
            and v >= 0
        }
        self.usage_events.append(self.last_usage)
        content = choice["message"].get("content")
        if (
            choice.get("finish_reason") != "stop"
            or not isinstance(content, str)
            or not content.strip()
        ):
            raise ValueError("评审输出为空或被截断，不猜测评审结果")
        return content.strip()


@contextmanager
def exclusive_review(out):
    """同一评审目录只允许运行一个进程，防止重复付费和写入互相覆盖。"""
    lock = out / ".review.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        yield
    finally:
        lock.unlink(missing_ok=True)


def verified_historical_path(root, relative, expected, frozen):
    """仅供旧报告复算：核对原代码归档；运行评测仍须匹配当前代码。"""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("冻结路径越界")
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return path
    # 数据不能借旧代码快照绕过校验；只接受清单登记的原Python文件。
    if not relative.endswith(".py") or not relative.startswith(("src/", "scripts/")):
        raise ValueError("冻结输入已变化：" + relative)
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    if manifest["files"].get(relative) != expected:
        raise ValueError("历史代码未登记：" + relative)
    archived = (frozen / "code" / relative).resolve()
    if not archived.is_relative_to((frozen / "code").resolve()):
        raise ValueError("历史代码路径越界")
    if hashlib.sha256(archived.read_bytes()).hexdigest() != expected:
        raise ValueError("历史代码哈希不符：" + relative)
    return archived
