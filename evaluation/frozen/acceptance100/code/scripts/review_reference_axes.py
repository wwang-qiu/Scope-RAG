"""重评已保存答案，不重新生成；两次隔离调用分别评来源支持和任务完成。"""

import argparse
import getpass
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError
from run_comparison100 import JudgeClient

from scope_rag.evaluation_axes import (
    FACTS_PROMPT,
    TASK_PROMPT,
    FactsReview,
    TaskReview,
    facts_payload,
    summarize_axes,
    task_payload,
    validate_facts,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evaluation/reports/reference_comparison"
PILOT = ["C001", "C008", "C020", "C024", "C065", "C091"]
CALIBRATION = ["C008", "C020", "C091"]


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


def sha(path):
    """计算不可变输入及评审代码摘要。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    """读取UTF8 JSON，不读取密钥文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    """原子保存新评审，不覆盖旧实验原判。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def inputs():
    """读取已有300份答案、生成证据与金标父条件，避免再次生成。"""
    raw = read(BASE / "combined-answers.json")
    assert raw["complete"] and len(raw["rows"]) == 300
    cases = {c["id"]: c for c in read(ROOT / "evaluation/comparison100-cases.json")["cases"]}
    evidence = read(BASE / "evidence.json")
    parents = {
        p["parent_id"]: p for p in read(ROOT / "data/processed/chunks/parents.json")["parents"]
    }
    return raw, cases, evidence, parents


def prepare(out, selection):
    """先冻结评审样本、隔离载荷与提示词；本阶段不调用API。"""
    if (out / "config.json").exists():
        raise ValueError("评审已冻结，不覆盖")
    raw, cases, evidence, parents = inputs()
    selected = CALIBRATION if selection == "calibration" else PILOT
    rows = [r for r in raw["rows"] if selection == "all" or r["id"] in selected]
    payloads = []
    for row in rows:
        case = cases[row["id"]]
        seen = [] if row["arm"] == "no_context" else evidence[row["id"]]
        required = {pid for g in case["gold_evidence"] for pid in g["required_parent_ids"]}
        payloads.append(
            {
                "id": row["id"],
                "arm": row["arm"],
                "answerable": case["answerable"],
                "facts": facts_payload(case, row["answer"], seen),
                "task": task_payload(
                    case, row["answer"], seen, [parents[pid] for pid in sorted(required)]
                ),
            }
        )
    save(out / "payloads.json", payloads)
    paths = [
        BASE / "combined-answers.json",
        BASE / "evidence.json",
        ROOT / "evaluation/comparison100-cases.json",
        ROOT / "data/processed/chunks/parents.json",
        ROOT / "src/scope_rag/evaluation_axes.py",
        Path(__file__),
        ROOT / "scripts/run_comparison100.py",
        out / "payloads.json",
    ]
    save(
        out / "config.json",
        {
            "selection": selection,
            "case_ids": selected if selection != "all" else sorted(cases),
            "answers": len(rows),
            "planned_api_calls": len(rows) * 2,
            "model": read(BASE / "config.json")["model"],
            "facts_prompt": FACTS_PROMPT,
            "task_prompt": TASK_PROMPT,
            "hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
            "evaluation_unit": "claim faithfulness; separate task correctness/completeness/refusal",
            "failures": "No retries; partial reviews saved; failures reported separately",
            "limitations": [
                "same model judge, requires source audit",
                "not a new independent test set",
            ],
        },
    )
    print(
        "PREPARED",
        len(rows),
        "answers,",
        len(rows) * 2,
        "review calls; no API calls made",
        flush=True,
    )


def verify(out):
    """任何答案、证据、金标或评审规则变化都停止沿用本轮。"""
    cfg = read(out / "config.json")
    for name, value in cfg["hashes"].items():
        if sha(ROOT / name) != value:
            raise ValueError("冻结输入变化：" + name)
    return cfg


def review(out):
    """分别调用两个裁判；事实裁判看不到金标，单项失败不抹掉另一项。"""
    cfg = verify(out)
    key = os.getenv("DEEPSEEK_API_KEY") or getpass.getpass("DeepSeek review key: ")
    client = JudgeClient(key, model=cfg["model"])
    path = out / "reviews.json"
    result = read(path) if path.exists() else {"complete": False, "rows": []}
    done = {(r["id"], r["arm"]) for r in result["rows"]}
    for payload in read(out / "payloads.json"):
        if (payload["id"], payload["arm"]) in done:
            continue
        row = {
            "id": payload["id"],
            "arm": payload["arm"],
            "answerable": payload["answerable"],
            "facts_review": None,
            "task_review": None,
            "errors": {},
            "in_progress": True,
        }
        result["rows"].append(row)
        save(path, result)
        before = client.call_count
        for axis, prompt, schema in [
            ("facts", cfg["facts_prompt"], FactsReview),
            ("task", cfg["task_prompt"], TaskReview),
        ]:
            content = None
            try:
                content = client._request_content(
                    [
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {**payload[axis], "output_schema": schema.model_json_schema()},
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    task="quality_axes",
                )
                value = schema.model_validate_json(content, strict=True)
                if axis == "facts":
                    validate_facts(
                        value, payload["facts"]["answer"], payload["facts"]["generation_evidence"]
                    )
                row[axis + "_review"] = value.model_dump()
            except Exception as exc:
                row["errors"][axis] = type(exc).__name__
                if isinstance(exc, ValidationError):
                    row.setdefault("validation_details", {})[axis] = exc.errors(
                        include_input=False, include_url=False
                    )
                if isinstance(content, str):
                    row.setdefault("response_hashes", {})[axis] = hashlib.sha256(
                        content.encode()
                    ).hexdigest()

            save(path, result)
        row["api_calls"] = client.call_count - before
        row["in_progress"] = False
        save(path, result)
        print(
            "REVIEW",
            row["id"],
            row["arm"],
            "OK" if not row["errors"] else row["errors"],
            flush=True,
        )
    result["complete"] = (
        len(result["rows"]) == cfg["answers"]
        and len({(r["id"], r["arm"]) for r in result["rows"]}) == cfg["answers"]
        and all(not r.get("in_progress") for r in result["rows"])
    )
    save(path, result)
    groups = {
        arm: summarize_axes([r for r in result["rows"] if r["arm"] == arm])
        for arm in ["no_context", "rag", "checked"]
    }
    save(
        out / "summary.json",
        {
            "complete": result["complete"],
            "metrics": groups,
            "note": "Rubric changes are not product improvements.",
        },
    )
    print(json.dumps(groups, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "review"])
    parser.add_argument("--set", choices=["pilot", "calibration", "all"], default="pilot")
    args = parser.parse_args()
    out = ROOT / "evaluation/reports" / ("review_axes_" + args.set)
    if args.stage == "prepare":
        prepare(out, args.set)
    else:
        with exclusive_review(out):
            review(out)
