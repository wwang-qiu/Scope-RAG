"""Milvus候选知识库：校验本地快照、导入正文及向量、显式范围过滤检索。"""

import hashlib
import json
from pathlib import Path

import numpy as np

from scope_rag.retrieval.scope_rules import GENERAL_CATEGORY_SOURCES, scope_matches


# 功能：核对快照文件哈希，拒绝源文件与清单不一致。
def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"文件哈希不符：{path.name}")
    return raw


class PolicyBundle:
    # 功能：加载候选向量包并验证模型、映射、来源版本及父上下文引用。
    def __init__(self, root: Path, directory: Path):
        self.raw_manifest = (directory / "manifest.json").read_bytes()
        self.manifest = json.loads(self.raw_manifest)
        if self.manifest["schema_version"] != 2:
            raise ValueError("向量包格式版本不支持")
        files = {
            name: checked(directory / name, digest)
            for name, digest in self.manifest["files"].items()
        }
        source_manifest = checked(
            root / "data/processed/chunks/manifest.json", self.manifest["input_manifest_sha256"]
        )
        source = json.loads(source_manifest)
        if source.get("manual_review_sha256"):
            checked(
                root / "evaluation/reports/manual-review-confirmation.json",
                source["manual_review_sha256"],
            )
        for name in ("chunks.json", "parents.json"):
            if hashlib.sha256(files[name]).hexdigest() != source["files"][name]:
                raise ValueError("向量包和切分结果不一致")
        materials = json.loads(
            checked(
                root / "data/processed/materials-manifest.json", source["input_manifest_sha256"]
            )
        )
        checked(
            root / "evaluation/reports/policy-scope-and-conflicts.json",
            source["scope_report_sha256"],
        )
        for document in materials["documents"]:
            for kind in ("body", "structure", "parse"):
                path = (root / document[kind + "_path"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("来源路径越界")
                checked(path, document[kind + "_sha256"])
        self.chunks = json.loads(files["chunks.json"])["chunks"]
        parent_list = json.loads(files["parents.json"])["parents"]
        self.parents = {p["parent_id"]: p for p in parent_list}
        self.vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
        ids = [c["chunk_id"] for c in self.chunks]
        if (
            ids != self.manifest["row_to_chunk_id"]
            or len(set(ids)) != len(ids)
            or len(self.parents) != len(parent_list)
        ):
            raise ValueError("知识块或父上下文映射错误")
        if (
            self.vectors.shape != (len(ids), self.manifest["dimension"])
            or len(ids) != self.manifest["chunk_count"]
            or self.vectors.dtype != np.float32
            or not np.isfinite(self.vectors).all()
            or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("向量数量、维度、数值或归一化不符")
        for chunk in self.chunks:
            for pid in [
                chunk["parent_id"],
                chunk["complete_unit_id"],
                *chunk["required_parent_ids"],
            ]:
                if pid not in self.parents or self.parents[pid]["source_id"] != chunk["source_id"]:
                    raise ValueError("父上下文缺失或跨来源")
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.digest = hashlib.sha256(self.raw_manifest).hexdigest()
        self.collection = "scope_policy_candidates_" + self.digest[:16]


# 功能：生成受限字段的精确过滤条件，默认只允许审核准入的条目。
def scope_filter(seller_type, category, allow_candidates=False):
    if not seller_type or not category:
        raise ValueError("必须明确商家类型和商品类别")
    expression = (
        f"seller_type == {json.dumps(seller_type, ensure_ascii=False)} and "
        f"product_category == {json.dumps(category, ensure_ascii=False)}"
    )
    general = [sid for sid, seller in GENERAL_CATEGORY_SOURCES.items() if seller == seller_type]
    if general:
        expression = (
            f"seller_type == {json.dumps(seller_type, ensure_ascii=False)} and "
            f"(product_category == {json.dumps(category, ensure_ascii=False)} or "
            f'(product_category == "" and source_id in {json.dumps(general)}))'
        )
    if not allow_candidates:
        expression += " and index_admission_approved == true"
    return expression


class MilvusPolicyStore:
    # 功能：建立带超时的Milvus连接，集合名绑定完整候选快照，避免混入旧版本。
    def __init__(self, bundle, uri="http://127.0.0.1:19530", client=None):
        if client is None:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=uri, timeout=30)
        self.client = client
        self.bundle = bundle
        self.collection = bundle.collection

    # 功能：创建明确字段及精确余弦索引，用稳定Chunk ID幂等写入完整候选快照。
    def ingest(self):
        from pymilvus import DataType, MilvusClient

        b, client = self.bundle, self.client
        description = "Scope-RAG candidate snapshot " + b.digest
        if not client.has_collection(self.collection):
            schema = MilvusClient.create_schema(
                auto_id=False, enable_dynamic_field=False, description=description
            )
            schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=b.manifest["dimension"])
            for name, length in [
                ("source_id", 128),
                ("seller_type", 128),
                ("product_category", 128),
                ("review_status", 256),
                ("snapshot", 64),
                ("text", 65535),
            ]:
                schema.add_field(name, DataType.VARCHAR, max_length=length)
            schema.add_field("index_admission_approved", DataType.BOOL)
            schema.add_field("metadata", DataType.JSON)
            indexes = MilvusClient.prepare_index_params()
            indexes.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
            client.create_collection(
                collection_name=self.collection,
                schema=schema,
                index_params=indexes,
                description=description,
                consistency_level="Strong",
            )
        else:
            existing = client.describe_collection(self.collection)
            if existing["description"] not in ("", description):
                raise ValueError("已有集合不是当前候选快照，拒绝覆盖")
            # 兼容首版SDK忽略集合description参数的情况：必须先逐条核对才允许重写。
            self.verify()
        for start in range(0, len(b.chunks), 64):
            rows = []
            for row in range(start, min(start + 64, len(b.chunks))):
                c = b.chunks[row]
                rows.append(
                    {
                        "chunk_id": c["chunk_id"],
                        "vector": b.vectors[row].tolist(),
                        "source_id": c["source_id"],
                        "text": c["text"],
                        "seller_type": c["scope"].get("seller_type") or "",
                        "product_category": c["scope"].get("product_category") or "",
                        "review_status": c["review_status"],
                        "index_admission_approved": c["index_admission_approved"],
                        "snapshot": b.digest,
                        "metadata": c,
                    }
                )
            client.upsert(collection_name=self.collection, data=rows)
        client.flush(collection_name=self.collection)
        client.load_collection(collection_name=self.collection)
        self.verify()
        return {
            "collection": self.collection,
            "count": len(b.chunks),
            "dimension": b.manifest["dimension"],
            "index": "FLAT",
            "metric": "COSINE",
            "status": "development_candidate",
        }

    # 功能：读取全部主键及正文元数据核对，拒绝少写、错配或混入其他快照。
    def verify(self):
        rows = self.client.query(
            collection_name=self.collection,
            filter="",
            output_fields=["chunk_id", "text", "metadata", "snapshot", "vector"],
            limit=len(self.bundle.chunks) + 1,
            consistency_level="Strong",
        )
        if len(rows) != len(self.bundle.chunks):
            raise ValueError("Milvus条目数与快照不同")
        if {r["chunk_id"] for r in rows} != set(self.bundle.by_id):
            raise ValueError("Milvus主键集合不符")
        vector_by_id = dict(
            zip(self.bundle.manifest["row_to_chunk_id"], self.bundle.vectors, strict=True)
        )
        for row in rows:
            expected = self.bundle.by_id[row["chunk_id"]]
            if (
                row["text"] != expected["text"]
                or row["metadata"] != expected
                or row["snapshot"] != self.bundle.digest
            ):
                raise ValueError("Milvus正文或元数据错配")
            if not np.allclose(row["vector"], vector_by_id[row["chunk_id"]], atol=1e-6):
                raise ValueError("Milvus向量与正文绑定错误")

    # 功能：使用兼容模型编码问题，在显式范围和审核过滤内召回候选证据。
    def search(self, question, encoder, seller_type, category, top_k=3, allow_candidates=False):
        if not question.strip() or type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("问题不能为空，top_k必须为1到100的整数")
        if encoder.manifest != self.bundle.manifest["model"]:
            raise ValueError("查询模型与建库模型不匹配")
        expression = scope_filter(seller_type, category, allow_candidates)
        vector = encoder.encode([question], is_query=True)[0]
        if (
            vector.shape != (self.bundle.manifest["dimension"],)
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1)
        ):
            raise ValueError("查询向量非法")
        results = self.client.search(
            collection_name=self.collection,
            data=[vector.tolist()],
            anns_field="vector",
            filter=expression,
            limit=top_k,
            search_params={"metric_type": "COSINE", "params": {}},
            output_fields=["chunk_id", "metadata", "snapshot"],
            consistency_level="Strong",
        )[0]
        hits = []
        for rank, result in enumerate(results, 1):
            entity = result["entity"]
            chunk = entity["metadata"]
            if entity["snapshot"] != self.bundle.digest or chunk != self.bundle.by_id.get(
                entity["chunk_id"]
            ):
                raise ValueError("检索返回的元数据与本地快照不符")
            if not scope_matches(chunk, seller_type, category) or (
                not allow_candidates and not chunk["index_admission_approved"]
            ):
                raise ValueError("检索范围或审核过滤失效")
            hits.append({"rank": rank, "score": float(result["distance"]), **chunk})
        return {
            "status": "retrieval_candidates" if hits else "no_eligible_evidence",
            "collection": self.collection,
            "filter": expression,
            "allow_candidates": allow_candidates,
            "hits": hits,
            "note": "相似度不是正确率；返回候选证据，不生成答案、不自动展开父上下文。",
        }
