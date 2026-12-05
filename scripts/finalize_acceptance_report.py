"""核验冻结100题并发布首次成绩；补测、失败、裁判分歧独立保留。"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scope_rag.evaluation_axes import (  # noqa: E402 - support the local src checkout
    FactsReview,
    TaskReview,
    summarize_axes,
    validate_facts,
)
from scope_rag.evaluation_support import verified_historical_path  # noqa: E402

OUT = ROOT / "evaluation/reports/acceptance100"


def read(path):
    """读取已结束的本地评测JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    """对冻结输入或审计产物计算SHA256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    """以原子替换写汇总，避免产生半份JSON。"""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def keyed(rows):
    """建立题目与组别映射，拒绝重复或非法组别。"""
    result = {(r["id"], r["arm"]): r for r in rows}
    if len(result) != len(rows) or any(k[1] not in {"baseline", "optimized"} for k in result):
        raise ValueError("重复题目或非法组别")
    return result


def finalize():
    """首次结果为主，检查来源复核覆盖后输出可公开摘要和本地审计报告。"""
    cfg = read(OUT / "config.json")
    frozen = ROOT / "evaluation/frozen/acceptance100"
    archived_manifest = read(frozen / "manifest.json")
    if archived_manifest["config_sha256"] != sha(OUT / "config.json"):
        raise ValueError("历史归档与评测配置不匹配")
    for name, digest in cfg["hashes"].items():
        verified_historical_path(ROOT, name, digest, frozen)
    freeze = read(OUT / "evidence-freeze.json")
    if sha(OUT / "evidence-packages.json") != freeze["evidence_sha256"]:
        raise ValueError("生成证据变化")
    if sha(OUT / "retrieval.json") != freeze["retrieval_sha256"]:
        raise ValueError("检索结果变化")
    original = read(OUT / "answers.json")
    rows = keyed(original["rows"])
    if not original["complete"] or len(rows) != 200 or any(r["in_progress"] for r in rows.values()):
        raise ValueError("首次运行未完整结束")
    cases = read(ROOT / "evaluation/acceptance100-cases.json")["cases"]
    if set(rows) != {(c["id"], a) for c in cases for a in ("baseline", "optimized")}:
        raise ValueError("题目覆盖不一致")
    supplements = keyed(read(OUT / "review-supplements-final.json")["rows"])
    audit_data = read(OUT / "manual-audit-final.json")
    audited = keyed(audit_data["rows"])
    plan = read(OUT / "audit-plan.json")
    fixed = {(cid, a) for cid in plan["case_ids"] for a in plan["arms"]}
    if not fixed <= audited.keys():
        raise ValueError("固定30份复核不全")
    combined = []
    required = set(fixed)
    for key, row in rows.items():
        value = dict(row)
        if row["result"] is None:
            required.add(key)
            if key not in audited or audited[key]["status"] != "no_valid_answer":
                raise ValueError("失败尝试缺少说明：" + str(key))
            combined.append(value)
            continue
        answer = row["result"]["answer"]
        digest = hashlib.sha256(answer.encode()).hexdigest()
        value["answer_sha256"] = digest
        value["review_origins"] = {}
        if key in audited and audited[key].get("answer_sha256") != digest:
            raise ValueError("复核答案摘要不匹配：" + str(key))
        supplement = supplements.get(key, {})
        if supplement and supplement["answer_sha256"] != digest:
            raise ValueError("补充评审答案摘要不匹配")
        for axis in ("facts", "task"):
            field = axis + "_review"
            if value.get(field) is not None:
                value["review_origins"][axis] = "model"
            else:
                if not row["errors"] or field not in supplement:
                    raise ValueError("缺少评审：" + str(key))
                value[field] = supplement[field]
                value["review_origins"][axis] = "assistant_source_supplement"
        facts = FactsReview.model_validate(value["facts_review"], strict=True)
        validate_facts(facts, answer)
        TaskReview.model_validate(value["task_review"], strict=True)
        if (
            row["errors"]
            or any(c.label != "supported" for c in facts.claims)
            or (
                value["task_review"]["correctness"] != "correct"
                or value["task_review"]["completeness"] != "complete"
            )
        ):
            required.add(key)
        combined.append(value)
    if not required <= audited.keys():
        raise ValueError("异常或分歧复核不全：" + str(sorted(required - audited.keys())))
    quality = {}
    for arm in ("baseline", "optimized"):
        group = [r for r in combined if r["arm"] == arm]
        metrics = summarize_axes(group)
        claims = [c for r in group if r.get("facts_review") for c in r["facts_review"]["claims"]]
        unsupported_answers = sum(
            any(c["label"] == "unsupported" for c in r["facts_review"]["claims"])
            for r in group
            if r.get("facts_review")
        )
        metrics.update(
            {
                "valid_answers": sum(r["result"] is not None for r in group),
                "failed_generations": sum(r["result"] is None for r in group),
                "supported_claims": sum(c["label"] == "supported" for c in claims),
                "unsupported_claims": sum(c["label"] == "unsupported" for c in claims),
                "unsupported_answers": unsupported_answers,
                "supplemented_facts_reviews": sum(
                    r.get("review_origins", {}).get("facts") == "assistant_source_supplement"
                    for r in group
                ),
                "api_calls": sum(r["api_calls"] for r in group),
            }
        )
        if unsupported_answers == 0 and metrics["factual_answers"]:
            metrics["zero_observed_approx_95_upper_bound"] = 3 / metrics["factual_answers"]
        quality[arm] = metrics
    follow_path = OUT / "generation-followup/answers.json"
    follow = read(follow_path)
    follow_plan = read(OUT / "generation-followup/followup-plan.json")
    expected = {k for k, r in rows.items() if r["result"] is None}
    attempts = [r for r in follow["rows"] if not r.get("reused_first_success")]
    if not follow["complete"] or set(keyed(attempts)) != expected:
        raise ValueError("补测范围或结束状态不符")
    if set(map(tuple, follow_plan["failed_keys"])) != expected:
        raise ValueError("补测计划不符")
    follow_audits = keyed(read(OUT / "generation-followup/source-audit.json")["rows"])
    if not expected <= follow_audits.keys():
        raise ValueError("补测来源复核不全")
    follow_summary = {
        "attempts": len(attempts),
        "valid_answers": sum(r["result"] is not None for r in attempts),
        "remaining_failed": [
            {"id": r["id"], "arm": r["arm"], "errors": r["errors"]}
            for r in attempts
            if r["result"] is None
        ],
        "replaces_first_answers": False,
        "diagnostic_limit": "日志只存异常类型，未存具体失败检查，不能确认每题的校验失败根因。",
    }
    report = {
        "as_of": "2026-12-05",
        "complete": True,
        "evaluation_closed": True,
        "resume_ready": {
            "retrieval": True,
            "faithfulness": "qualified_offline_result_only",
            "online_hallucination_rate": False,
        },
        "case_counts": {
            "total": 100,
            "retrieval": 80,
            "negative_or_missing_conditions": 20,
            "first_generation_attempts_per_arm": 100,
        },
        "retrieval": read(OUT / "retrieval.json")["metrics"],
        "first_attempt_quality": quality,
        "raw_model_quality": {
            a: summarize_axes([r for r in original["rows"] if r["arm"] == a])
            for a in ("baseline", "optimized")
        },
        "followup": follow_summary,
        "audit": {
            "fixed_planned": len(fixed),
            "fixed_reviewed": len(fixed & audited.keys()),
            "first_records_reviewed": len(audited),
            "followup_reviewed": len(follow_audits),
            "reviewer": "assistant source review; not external human gold",
            "model_labels_overwritten": False,
        },
        "method": {
            "baseline": cfg["baseline"],
            "optimized": cfg["optimized"],
            "shared": cfg["shared"],
            "model": cfg["model"],
            "faithfulness": (
                "supported claims / all extracted claims; unknown included in denominator"
            ),
            "unsupported_answer_rate": (
                "answers with >=1 unsupported claim / reviewed factual answers"
            ),
            "pure_refusals": (
                "no claims; excluded from claim-based faithfulness "
                "and unsupported-answer denominator"
            ),
        },
        "limitations": cfg["limitations"]
        + [
            "同模型评审与助手来源复核，仍有边界句、条件完整性及引用错配分歧，未将原模型标签改高。",
            "质量指标仅对取得有效答案且评审完成的子集计算，必须同时报告首次失败率。",
            "补充评审的声明粒度会影响忠实度分母，不解释为产品优化。",
            "优化组91份事实回答未观察到确认unsupported，不能写成线上零幻觉或下降100%。",
            "两组均最多一次修正；本实验未测多轮检索、工具任务、线上性能或统计显著性。",
        ],
        "historical_code_archive": {
            "manifest": "evaluation/frozen/acceptance100/manifest.json",
            "sha256": sha(frozen / "manifest.json"),
            "purpose": "recompute historical scores, not evaluate refactored code",
        },
        "hashes": {
            n: sha(OUT / n)
            for n in [
                "config.json",
                "cases-freeze.json",
                "evidence-freeze.json",
                "retrieval.json",
                "answers.json",
                "review-supplements.json",
                "review-supplements-final.json",
                "manual-audit-final.json",
                "audit-plan.json",
                "generation-followup/answers.json",
                "generation-followup/source-audit.json",
            ]
        },
    }
    write(OUT / "final-report.json", report)
    write(ROOT / "evaluation/acceptance100-summary.json", report)
    write(
        ROOT / "evaluation/acceptance100-audit.json",
        {
            "reviewer": audit_data["reviewer"],
            "first_attempt": audit_data["rows"],
            "followup": list(follow_audits.values()),
            "scope": "audit notes and hashes; original answers retained locally",
        },
    )
    write(
        OUT / "combined-reviews.json",
        [
            {
                k: r.get(k)
                for k in (
                    "id",
                    "arm",
                    "answer_sha256",
                    "review_origins",
                    "facts_review",
                    "task_review",
                    "errors",
                )
            }
            for r in combined
        ],
    )
    summary_path = ROOT / "evaluation/results-summary.json"
    overall = read(summary_path)
    overall["as_of"] = "2026-12-05"
    overall["acceptance100"] = {
        "report": "evaluation/acceptance100-summary.json",
        "sha256": sha(OUT / "final-report.json"),
        "retrieval": report["retrieval"],
        "first_attempt_quality": quality,
        "followup": follow_summary,
        "external_blind_test": False,
        "source_audit_completed": True,
    }
    write(summary_path, overall)
    print(
        json.dumps(
            {
                "retrieval": report["retrieval"],
                "quality": quality,
                "followup": follow_summary,
                "audit": report["audit"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    finalize()
