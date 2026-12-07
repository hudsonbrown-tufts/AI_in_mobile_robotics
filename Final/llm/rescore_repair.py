"""How much the fixed plan repair (skills_spec.repair_plan) helps: re-score SAVED answers, no model needed.

    .venv/Scripts/python Final/llm/rescore_repair.py
Writes Final/results/repair_rescore.json and prints before/after per run.
Note: the repair rules were designed from the Stage 3 failures on the 60-command set; the hold-out
failures had also been seen (two of them: an extra status step), so the hold-out numbers here are
not fully blind.
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "smart-glasses" / "python"))
sys.path.insert(0, str(HERE))
import skills_spec as SS  # noqa: E402
from bench import SETS, args_match  # noqa: E402


def score_obj(exp, obj, problems):
    got = obj.get("plan", []) if isinstance(obj, dict) else []
    skills_ok = [g.get("skill") for g in got] == [e["skill"] for e in exp["plan"]]
    return (not problems) and skills_ok and all(args_match(e, g) for e, g in zip(exp["plan"], got))


out = []
for f in sorted(glob.glob(str(HERE.parent / "results" / "llm_bench_qwen2.5-*-grammar-p2*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    s = d["summary"]
    if "retry" in s["mode"]:
        continue
    fmt, cases = s.get("format", "json"), {c: (cat, e) for cat, c, e in SETS[s.get("set", "main")]}
    before = after = 0
    changed = []
    for r in d["rows"]:
        if "error" in r or r["command"] not in cases:
            continue
        cat, exp = cases[r["command"]]
        obj, problems = SS.parse_any(r["answer"], fmt)
        before += score_obj(exp, obj, problems) if obj else 0
        if obj is None:
            continue
        fixed, notes = SS.repair_plan(obj, r["command"])
        ok = score_obj(exp, fixed, SS.check_plan(fixed))
        after += ok
        if notes:
            changed.append({"command": r["command"], "notes": notes, "now_correct": ok,
                            "plan": fixed["plan"]})
    n = len([r for r in d["rows"] if "error" not in r])
    row = {"run": Path(f).name, "model": s["model"], "format": fmt, "set": s.get("set", "main"),
           "correct_before": before, "correct_after": after, "n": n, "changed": changed}
    out.append(row)
    print(f"{s['model']:<13} {fmt:<8} {s.get('set','main'):<8} {before:>2} -> {after:>2} / {n}   "
          f"({len(changed)} plans repaired, {sum(c['now_correct'] for c in changed)} now right)")
(HERE.parent / "results" / "repair_rescore.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
