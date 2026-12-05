"""本地BGE Cross-Encoder重排：成对编码问题和候选，不更新知识库向量。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


# 功能：流式核对外部模型文件，避免启动时额外读取整份大权重到内存。
def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class BgeCrossEncoder:
    # 功能：核对固定模型清单，加载本地分词器和受限线程CPU会话，不联网下载。
    def __init__(self, model_dir: Path, batch_size=2):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("重排批大小必须为正整数")
        self.manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))
        if (
            self.manifest["model_id"] != "BAAI/bge-reranker-base"
            or self.manifest["score_type"] != "raw_logit"
        ):
            raise ValueError("不是受支持的重排模型")
        for entry in self.manifest["files"]:
            path = (model_dir / entry["path"]).resolve()
            if not path.is_relative_to(model_dir.resolve()) or file_digest(path) != entry["sha256"]:
                raise ValueError("重排模型文件哈希或路径不符")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.pad_id = config["pad_token_id"]
        self.batch_size = batch_size
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        if self.inputs - {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError("不支持的ONNX输入字段")

    # 功能：对问题与文档成对编码，拒绝超长输入，分批返回相关性logit而非向量。
    def score(self, question, documents):
        if not question.strip() or any(not text.strip() for text in documents):
            raise ValueError("重排问题或正文不能为空")
        if not documents:
            return []
        pairs = self.tokenizer.encode_batch([(question, text) for text in documents])
        if any(len(pair.ids) > self.manifest["max_pair_tokens"] for pair in pairs):
            raise ValueError("问题和候选合计超过重排输入预算，不能静默截断")
        scores = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            width = max(len(pair.ids) for pair in batch)
            arrays = {
                "input_ids": np.full((len(batch), width), self.pad_id, dtype=np.int64),
                "attention_mask": np.zeros((len(batch), width), dtype=np.int64),
                "token_type_ids": np.zeros((len(batch), width), dtype=np.int64),
            }
            for row, pair in enumerate(batch):
                length = len(pair.ids)
                arrays["input_ids"][row, :length] = pair.ids
                arrays["attention_mask"][row, :length] = pair.attention_mask
                arrays["token_type_ids"][row, :length] = pair.type_ids
            output = self.session.run(None, {name: arrays[name] for name in self.inputs})[0]
            values = np.asarray(output).reshape(-1)
            if len(values) != len(batch) or not np.isfinite(values).all():
                raise ValueError("重排模型返回非法分数或数量不符")
            scores.extend(float(value) for value in values)
        return scores


# 功能：保留召回来源与旧排名，按重排分数排序，不修改候选原始记录。
def rank_candidates(hits, scores):
    if len(hits) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("重排分数数量或数值不符")
    if len({h["chunk_id"] for h in hits}) != len(hits):
        raise ValueError("重排候选ID重复")
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    return [
        {
            **hits[i],
            "pre_rerank_rank": hits[i]["rank"],
            "rrf_score": hits[i]["score"],
            "rank": rank,
            "score": float(scores[i]),
            "score_type": "cross_encoder_logit",
        }
        for rank, i in enumerate(order, 1)
    ]


class RerankedPolicySearch:
    # 功能：绑定混合召回和重排器，固定仅重排融合前10条，维持对比候选不变。
    def __init__(self, retriever, reranker, candidate_k=10):
        if type(candidate_k) is not int or not 1 <= candidate_k <= retriever.recall_k:
            raise ValueError("重排候选数量超出混合召回预算")
        self.retriever = retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.bundle = retriever.bundle
        self.collection = retriever.collection

    # 功能：检索范围与审核状态不变，对已召回候选打分，显式暴露模型失败。
    def search(self, question, encoder, seller_type, category, top_k=5, allow_candidates=False):
        if type(top_k) is not int or not 1 <= top_k <= self.candidate_k:
            raise ValueError("输出数量不能超过重排候选数")
        response = self.retriever.search(
            question, encoder, seller_type, category, self.candidate_k, allow_candidates
        )
        scores = self.reranker.score(question, [h["retrieval_text"] for h in response["hits"]])
        hits = rank_candidates(response["hits"], scores)[:top_k]
        return {
            **response,
            "method": "bm25_dense_rrf_cross_encoder",
            "config": {
                **response["config"],
                "reranker": self.reranker.manifest,
                "rerank_candidate_k": self.candidate_k,
                "rerank_input": "question_pair_retrieval_text",
            },
            "hits": hits,
            "note": "重排logit不是正确率，不修复缺失证据或自动批准候选。",
        }

    # 功能：多轮候选按ID去重，以原问题统一重排，避免不同查询分数直接混排。
    def merge_candidates(self, question, hits, result):
        unique = {h["chunk_id"]: h for h in hits}
        pool = [{**hit, "rank": i + 1} for i, hit in enumerate(unique.values())]
        scores = self.reranker.score(question, [hit["retrieval_text"] for hit in pool])
        return {**result, "hits": rank_candidates(pool, scores)[:10]}
