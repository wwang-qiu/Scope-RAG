"""自适应问答编排：直接交流、单轮证据、多轮补检索和追问消歧。"""

from scope_rag.generation.evidence import assemble_policy_evidence
from scope_rag.generation.planning import RESOLVE_PROMPT, ResolvedQuestion
from scope_rag.pipelines.qa import answer_from_evidence, flowchart_unavailable
from scope_rag.retrieval.adaptive import needs_resolution, rule_based_complexity
from scope_rag.retrieval.self_rag import SelfRAGLoop


class AdaptivePolicyQA:
    # 功能：延迟加载检索运行时和生成模型；普通问候不依赖Milvus或API密钥。
    def __init__(self, runtime_factory, client_factory, phase=None):
        self.runtime_factory, self.client_factory = runtime_factory, client_factory
        self.phase = phase or (lambda value: None)
        self.client = None

    # 功能：一个请求复用同一生成客户端，统一统计改写、评估、回答与修正调用。
    def model(self):
        self.phase("generation")
        if self.client is None:
            self.client = self.client_factory()
        return self.client

    # 功能：按路由执行问答；所有检索轮固定商家、品类、准入和快照。
    def run(
        self,
        question,
        seller_type,
        category,
        *,
        requested="auto",
        history=(),
        allow_candidates=False,
        max_hops=3,
    ):
        effective = question
        initial = rule_based_complexity(question, requested)
        if initial.strategy == "direct":
            return {
                "status": "answered",
                "answer": initial.direct_answer,
                "sources": [],
                "strategy": "direct",
                "route_reason": initial.reason,
                "retrieval_rounds": 0,
                "generation_calls": 0,
                "llm_calls": 0,
                "memory_used": False,
                "effective_question": effective,
                "trace": [],
                "stop_reason": "social_whitelist",
                "usage": {},
                "usage_complete": True,
            }
        memory_used = needs_resolution(question, history)
        if memory_used:
            resolved = self.model().control_json(
                "resolve",
                RESOLVE_PROMPT,
                {
                    "history": list(history)[-3:],
                    "question": question,
                    "scope": {"seller_type": seller_type, "category": category},
                },
                ResolvedQuestion,
            )
            if resolved.needs_clarification:
                return self.finish(
                    {
                        "status": "needs_clarification",
                        "sources": [],
                        "answer": "请补充追问所指的商品和状态，并确认商家与品类选择一致。",
                        "generation_calls": 0,
                        "strategy": "clarify",
                        "retrieval_rounds": 0,
                        "memory_used": True,
                        "effective_question": question,
                        "trace": [],
                    }
                )
            effective = resolved.question
        route = rule_based_complexity(effective, requested)
        # 追问消歧后的模型结果不能打开直接回答通道。
        strategy = route.strategy if route.strategy != "direct" else "single"
        self.phase("runtime")
        root, store, encoder, search = self.runtime_factory()

        # 功能：用同一范围调用真实混合检索和重排，不接受模型更改过滤条件。
        def retrieve(query):
            self.phase("retrieval")
            return search.search(query, encoder, seller_type, category, 5, allow_candidates)

        # 功能：每轮都组装并验证规范证据，保留父上下文且限制输入预算。
        def assemble(result):
            self.phase("evidence")
            return assemble_policy_evidence(
                result,
                store.bundle,
                root,
                seller_type=seller_type,
                category=category,
                count_tokens=lambda text: len(encoder.tokenizer.encode(text).ids),
                allow_candidates=allow_candidates,
            )

        if strategy == "multi":
            loop = SelfRAGLoop(retrieve, search.merge_candidates, assemble, self.model, max_hops)
            package, details = loop.retrieve(effective)
            if details["stop_reason"] == "assessment_failed":
                self.phase("generation")
                raise ValueError("DeepSeek证据评估未完成，不能确认本轮检索充分性")
        else:
            result = retrieve(effective)
            package = assemble(result)
            details = {
                "retrieval_rounds": 1,
                "stop_reason": "single_round",
                "evidence_assessment": "not_graded",
                "trace": [
                    {
                        "round": 1,
                        "query": effective,
                        "retrieved_ids": [h["chunk_id"] for h in result.get("hits", [])],
                    }
                ],
            }
        client = None
        if package.get("evidence") and not flowchart_unavailable(effective, package):
            client = self.model()
        self.phase("generation")
        answer = answer_from_evidence(
            effective,
            package,
            client,
            allow_candidates=allow_candidates,
            require_insufficient=(
                strategy == "multi" and details["evidence_assessment"] != "sufficient"
            ),
        )
        answer.update(
            strategy=strategy,
            route_reason=route.reason,
            memory_used=memory_used,
            effective_question=effective,
            **details,
        )
        return self.finish(answer)

    # 功能：输出所有已尝试的模型调用及已报告用量，不把多轮开销伪装为一次生成。
    def finish(self, answer):
        answer.setdefault("generation_calls", 0)
        answer["llm_calls"] = getattr(self.client, "call_count", 0) if self.client else 0
        events = getattr(self.client, "usage_events", []) if self.client else []
        answer["usage"] = {
            key: sum(event.get(key, 0) for event in events)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        answer["usage_complete"] = len(events) == answer["llm_calls"] and all(
            all(key in event for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
            for event in events
        )
        return answer
