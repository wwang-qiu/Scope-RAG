"""中文BM25与Milvus向量召回的RRF融合，保留严格范围及审核过滤。"""

import re

import jieba
from rank_bm25 import BM25Okapi

from scope_rag.retrieval.milvus_store import scope_filter
from scope_rag.retrieval.scope_rules import scope_matches


# 功能：统一查询和正文的中文分词，保留中文词、英文和数字，忽略纯标点。
def lexical_tokens(text):
    return [
        word
        for word in jieba.lcut(text.lower(), HMM=False)
        if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", word)
    ]


# 功能：按各路排名累加倒数排名分数，同一路重复ID不重复计分，并保留各路分数供排查。
def fuse(rankings, k=60):
    if type(k) is not int or k <= 0:
        raise ValueError("RRF常数必须为正整数")
    records = {}
    for branch, hits in rankings.items():
        seen = set()
        for position, hit in enumerate(hits, 1):
            cid = hit["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            if cid not in records:
                records[cid] = {**hit, "score": 0.0, "score_type": "rrf", "retrieval_branches": {}}
            records[cid]["score"] += 1 / (k + position)
            records[cid]["retrieval_branches"][branch] = {
                "rank": position,
                "raw_score": hit["score"],
            }
    ordered = sorted(records.values(), key=lambda h: (-h["score"], h["chunk_id"]))
    return [{**hit, "rank": rank} for rank, hit in enumerate(ordered, 1)]


class HybridPolicySearch:
    # 功能：绑定同一份不可变候选快照，缓存范围内的BM25索引，不缓存跨范围检索结果。
    def __init__(self, store, recall_k=20, rrf_k=60):
        if type(recall_k) is not int or not 1 <= recall_k <= 100:
            raise ValueError("每路召回数量必须为1到100的整数")
        if type(rrf_k) is not int or rrf_k <= 0:
            raise ValueError("RRF常数必须为正整数")
        self.store = store
        self.bundle = store.bundle
        self.collection = store.collection
        self.recall_k = recall_k
        self.rrf_k = rrf_k
        self.indexes = {}

    # 功能：先按与Milvus相同的范围和准入条件筛选，再建立该范围的关键词索引。
    def lexical(self, question, seller_type, category, allow_candidates):
        scope_filter(seller_type, category, allow_candidates)
        key = (seller_type, category, allow_candidates)
        if key not in self.indexes:
            chunks = [
                c
                for c in self.bundle.chunks
                if scope_matches(c, seller_type, category)
                and (allow_candidates or c["index_admission_approved"])
            ]
            pairs = [(c, lexical_tokens(c["text"])) for c in chunks]
            pairs = [(c, words) for c, words in pairs if words]
            self.indexes[key] = (pairs, BM25Okapi([words for _, words in pairs]) if pairs else None)
        pairs, index = self.indexes[key]
        query = lexical_tokens(question)
        if index is None or not query:
            return []
        scores = index.get_scores(query)
        query_words = set(query)
        # 没有任何词项交集的块不作为关键词命中；小语料负IDF不被错误当成无命中。
        candidates = [
            (i, float(scores[i]))
            for i, (_, words) in enumerate(pairs)
            if query_words.intersection(words)
        ]
        candidates.sort(key=lambda pair: (-pair[1], pairs[pair[0]][0]["chunk_id"]))
        return [
            {**pairs[i][0], "rank": rank, "score": score, "score_type": "bm25"}
            for rank, (i, score) in enumerate(candidates[: self.recall_k], 1)
        ]

    # 功能：两路扩大召回后融合，保留原始分数及排名，不进行模型重排或生成。
    def search(self, question, encoder, seller_type, category, top_k=3, allow_candidates=False):
        if not question.strip() or type(top_k) is not int or not 1 <= top_k <= self.recall_k:
            raise ValueError("问题不能为空，输出数量不能超过每路召回数量")
        # 兼容性、连接或范围错误直接暴露，不用静默降级隐藏配置问题。
        dense = self.store.search(
            question, encoder, seller_type, category, self.recall_k, allow_candidates
        )
        lexical = self.lexical(question, seller_type, category, allow_candidates)
        hits = fuse({"dense": dense["hits"], "bm25": lexical}, self.rrf_k)[:top_k]
        return {
            "status": "retrieval_candidates" if hits else "no_eligible_evidence",
            "method": "bm25_dense_rrf",
            "collection": self.store.collection,
            "filter": dense["filter"],
            "allow_candidates": allow_candidates,
            "config": {
                "recall_per_branch": self.recall_k,
                "rrf_k": self.rrf_k,
                "lexical_tokenizer": "jieba_HMM_false",
                "reranker": None,
            },
            "branch_counts": {"dense": len(dense["hits"]), "bm25": len(lexical)},
            "hits": hits,
            "note": "RRF分数不是余弦相似度或正确率；仅返回候选证据，尚未模型重排。",
        }
