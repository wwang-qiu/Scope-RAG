"""小规模本地向量检索基线，只返回候选证据，不生成政策结论。"""

import hashlib
import json
from pathlib import Path

import numpy as np

from scope_rag.retrieval.embedding import BgeEncoder


class VectorSearch:
    # 功能：验证向量、片段、映射与模型版本，加载同一份索引。
    def __init__(self, index_dir: Path, encoder: BgeEncoder):
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        for name, field in (("chunks.json", "chunks_sha256"), ("embeddings.npy", "vectors_sha256")):
            if hashlib.sha256((index_dir / name).read_bytes()).hexdigest() != manifest[field]:
                raise ValueError(f"索引文件与记录不匹配：{name}")
        if encoder.manifest != manifest["model"]:
            raise ValueError("查询模型与建库模型配置不同")
        bundle = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        ids = manifest["row_to_chunk_id"]
        chunks = bundle["chunks"]
        mapping = {chunk["chunk_id"]: chunk for chunk in chunks}
        if len(mapping) != len(chunks) or len(set(ids)) != len(ids) or set(ids) != set(mapping):
            raise ValueError("Chunk编号重复或行号映射缺失")
        self.chunks = [mapping[chunk_id] for chunk_id in ids]
        self.vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)
        if (
            self.vectors.shape != (len(ids), manifest["dimension"])
            or len(ids) != manifest["chunk_count"]
        ):
            raise ValueError("向量数量或维度与记录不符")
        if not np.isfinite(self.vectors).all() or not np.allclose(
            np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5
        ):
            raise ValueError("索引向量非法或未归一化")
        self.encoder = encoder

    # 功能：编码问题，在明确范围内计算点积并按相似度返回top-k候选。
    def search(self, question: str, top_k: int = 3, filters: dict | None = None) -> dict:
        if (
            not question.strip()
            or isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("问题不能为空，top_k必须为正整数")
        filters = filters or {}
        if set(filters) - {"platform", "seller_type", "product_category"}:
            raise ValueError("不支持的范围过滤字段")
        allowed = [
            row
            for row, chunk in enumerate(self.chunks)
            if all(chunk["scope"].get(key) == value for key, value in filters.items())
        ]
        if not allowed:
            return {"status": "no_scope_match", "hits": [], "filters": filters}
        query = self.encoder.encode([question], is_query=True)[0]
        if query.shape != (self.vectors.shape[1],) or not np.isfinite(query).all():
            raise ValueError("问题向量维度或数值非法")
        if not np.isclose(np.linalg.norm(query), 1, atol=1e-5):
            raise ValueError("问题向量未归一化")
        scores = self.vectors[allowed] @ query
        order = np.argsort(-scores, kind="stable")[:top_k]
        hits = []
        for position in order:
            row = allowed[int(position)]
            chunk = self.chunks[row]
            hits.append({"row": row, "score": float(scores[position]), **chunk})
        return {
            "status": "retrieval_candidates",
            "filters": filters,
            "hits": hits,
            "note": (
                "相似度不是正确率；未标定证据阈值，未自动理解商家类型或展开例外，"
                "结果不能直接视为最终答案"
            ),
        }
