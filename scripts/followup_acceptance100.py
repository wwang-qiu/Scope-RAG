"""仅补首次未取得有效答案的项；保留首次失败，不重生成已成功答案。"""

import json

import run_acceptance100 as runner

base = runner.OUT
runner.verify()
original = runner.read("answers.json")
if not original["complete"]:
    raise SystemExit("主评测尚未结束，请先等待其完成。")
failed = {(r["id"], r["arm"]) for r in original["rows"] if r["result"] is None}
if not failed:
    raise SystemExit("没有需要补生成的项目。")
ids = {cid for cid, arm in failed}
dataset = [c for c in runner.cases() if c["id"] in ids]
target = base / "generation-followup"
target.mkdir(exist_ok=True)
for name in [
    "config.json",
    "cases-freeze.json",
    "evidence-packages.json",
    "evidence-freeze.json",
    "retrieval.json",
]:
    path = target / name
    if not path.exists():
        path.write_bytes((base / name).read_bytes())
if not (target / "answers.json").exists():
    # 同题成功的一组仅用来跳过，补跑只触及缺答案的一组。
    seed = [
        {**r, "reused_first_success": True}
        for r in original["rows"]
        if r["id"] in ids and (r["id"], r["arm"]) not in failed
    ]
    (target / "answers.json").write_text(
        json.dumps({"complete": False, "rows": seed}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
(target / "followup-plan.json").write_text(
    json.dumps(
        {
            "reason": "首次生成在共同校验后仍未通过；单独补测，不删除首次失败",
            "failed_keys": sorted([list(k) for k in failed]),
            "regeneration_count": len(failed),
            "successful_first_answers_not_regenerated": True,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
runner.OUT = target
runner.cases = lambda: dataset
with runner.exclusive_review(target):
    runner.run()
    state = runner.read("answers.json")
    state["complete"] = len(state["rows"]) == len(dataset) * 2 and all(
        not r["in_progress"] for r in state["rows"]
    )
    runner.save("answers.json", state)
    runner.summarize()
print(
    "FOLLOWUP DONE: original failures preserved; do not report this as first-attempt success",
    flush=True,
)
