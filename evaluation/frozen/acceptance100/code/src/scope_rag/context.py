"""有预算的抽取式上下文管理；保留用户原话，不把摘要当政策证据。"""

import json
import re


# 功能：将文本拆成用于历史相关性匹配的中英文词及中文双字片段，不调用模型。
def terms(text):
    text = text.lower()
    words = set(re.findall(r"[a-z0-9_]+", text))
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(span[i : i + 2] for i in range(max(1, len(span) - 1)))
    return words


class ContextManager:
    # 功能：设置明确的字符参考预算，不把字符估算冒充生成模型精确token数。
    def __init__(self, max_chars=6000):
        if type(max_chars) is not int or max_chars < 64:
            raise ValueError("历史上下文预算至少64字符")
        self.max_chars = max_chars

    # 功能：按占用率执行去重、窗口和抽取式摘要，最后完整取舍原话而不截断条件。
    def prepare(self, question, history, max_turns=3):
        original = [t for t in history if isinstance(t, str) and t.strip()]
        before = len(json.dumps(original, ensure_ascii=False))
        ratio = before / self.max_chars
        stages = []
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("保留轮数必须为正整数")
        unique = list(original)
        if ratio >= 0.5 or len(set(original)) != len(original):
            unique = list(dict.fromkeys(original))
            stages.append("deduplicate")
        query = terms(question)
        window_size = max_turns * 2
        older = unique[:-window_size]
        window = unique[-window_size:]
        archive = []
        if ratio >= 0.7 or len(unique) > window_size:
            # 窗口外最多保留一个相关原话索引，防止长对话指代对象丢失。
            ranked = sorted(
                enumerate(older), key=lambda item: (-len(query & terms(item[1])), -item[0])
            )
            archive = [text for _, text in ranked[:1] if query & terms(text)]
            stages.append("sliding_window")
        working = [*archive, *window]
        if ratio >= 0.85 or len(working) > max_turns:
            recent = working[-min(2, max_turns) :]
            earlier = working[: -len(recent)] if recent else working
            ranked = sorted(
                enumerate(earlier), key=lambda item: (-len(query & terms(item[1])), -item[0])
            )
            selected = [text for _, text in ranked[: max(0, max_turns - len(recent))]] + recent
            stages.append("extractive_summary")
        else:
            selected = working[-max_turns:]
        kept = []
        # 最新内容优先；超长单条整条舍弃，不在规则中间硬切。
        for turn in reversed(selected):
            if len(json.dumps([turn, *kept], ensure_ascii=False)) <= self.max_chars:
                kept.insert(0, turn)
        after = len(json.dumps(kept, ensure_ascii=False))
        return kept, {
            "method": "source_preserving_extractive",
            "stages": stages,
            "before_chars": before,
            "after_chars": after,
            "budget_chars": self.max_chars,
            "removed_turns": len(original) - len(kept),
            "compression_ratio": round(1 - after / before, 4) if before else 0,
            "token_count_is_estimate": True,
        }


# 功能：对重复证据元数据做可逆压缩，政策原文、范围、条件和父上下文不删改。
def compress_reference_context(context, max_chars=12000):
    if len(context) < max_chars * 0.5:
        return context
    payload = json.loads(context)
    documents, keys, evidence = {}, {}, []
    for item in payload["evidence"]:
        # 仅把重复的来源元数据提取为字典，text和required_context_ids逐条保留。
        metadata = {
            key: item[key]
            for key in (
                "title",
                "section",
                "scope",
                "source_url",
                "review_status",
                "index_admission_approved",
                "source_information_gaps",
                "source_interpretation_notes",
                "conflict_ids",
            )
            if key in item
        }
        signature = json.dumps(metadata, sort_keys=True, ensure_ascii=False)
        if signature not in keys:
            ref = f"D{len(keys) + 1}"
            keys[signature] = ref
            documents[ref] = metadata
        evidence.append(
            {key: value for key, value in item.items() if key not in metadata}
            | {"document_ref": keys[signature]}
        )
    compact = json.dumps(
        {**payload, "documents": documents, "evidence": evidence},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return compact if len(compact) < len(context) else context


# 功能：验证压缩是可逆的，便于测试确保每条政策及其适用条件原样保留。
def expand_reference_context(context):
    payload = json.loads(context)
    documents = payload.pop("documents", {})
    if documents:
        payload["evidence"] = [
            {
                **documents[item["document_ref"]],
                **{k: v for k, v in item.items() if k != "document_ref"},
            }
            for item in payload["evidence"]
        ]
    return payload
