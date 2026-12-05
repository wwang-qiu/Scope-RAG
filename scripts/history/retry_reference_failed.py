"""只补本轮网络失败的16题，原始48条失败记录不覆盖。"""

import json

import run_reference_comparison as runner

base = runner.OUT
runner.verify()
original = json.loads((base / "answers.json").read_text(encoding="utf-8"))
failed = {r["id"] for r in original["rows"] if not r["success"]}
assert failed == {f"C{i:03}" for i in range(85, 101)}
assert all(not r["success"] for r in original["rows"] if r["id"] in failed)
selected = [c for c in runner.cases() if c["id"] in failed]
retry = base / "retry1"
retry.mkdir(exist_ok=True)
for name in ["config.json", "evidence.json", "retrieval.json"]:
    target = retry / name
    if not target.exists():
        target.write_bytes((base / name).read_bytes())
runner.OUT = retry
runner.cases = lambda: selected
runner.generate()
state = runner.read("answers.json")
assert len(state["rows"]) == 48
state["complete"] = True
state["note"] = "本补跑仅16题48组；原始100题的网络失败记录仍在上一层目录。"
runner.save("answers.json", state)
runner.summarize()
print("RETRY DONE: 16 cases, original failures preserved", flush=True)
