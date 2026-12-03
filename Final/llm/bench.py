"""Score a command LLM running on the board (llama-server) on the 60-command test set.

    python Final/llm/setup_llm.py serve qwen2.5-0.5b
    .venv/Scripts/python Final/llm/bench.py --model qwen2.5-0.5b              # Stage 2: no grammar
    .venv/Scripts/python Final/llm/bench.py --model qwen2.5-0.5b --grammar    # Stage 3

For every command:
  json_ok    the answer is a valid plan (parses, only real skills, sane arguments: skills_spec.check_plan)
  skills_ok  the skills are exactly the right ones in the right order
  correct    skills_ok AND the arguments match (text, angle, icon ...; wording-tolerant, see args_match)
  refusals   out-of-domain commands must be one cannot_do; in-domain commands must not be refused
  timing     tokens read / written and seconds (from llama-server's own timings, plus the wall clock)
Results: Final/results/llm_bench_<model>_<mode>_<time>.json, plus a printed table.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "smart-glasses" / "python"))
sys.path.insert(0, str(HERE))
import prompt as PR  # noqa: E402
import skills_spec as SS  # noqa: E402
from command_set import CASES  # noqa: E402
from command_set_holdout import CASES as HOLDOUT  # noqa: E402

SETS = {"main": CASES, "holdout": HOLDOUT}

RESULTS = HERE.parent / "results"


def norm(s):
    return re.sub(r"[\s\"'.!?,:;]+", " ", str(s).lower()).strip()


def text_match(expected, got, kind):
    """Loose text comparison: placeholders must be there; 'I am done' only needs 'done'; else same words."""
    if not isinstance(got, str):
        return False
    phs = SS.PLACEHOLDER.findall(expected)
    if phs:
        return all("{" + p + "}" in got for p in phs)
    if kind == "reply" and norm(expected) == "i am done":
        return "done" in norm(got) or "finished" in norm(got)
    if kind == "reply":                       # "reply done" -> "I am done" is fine: the asked words are in it
        return f" {norm(expected)} " in f" {norm(got)} "
    return norm(expected) == norm(got)


def args_match(exp, got):
    if exp["skill"] != got.get("skill"):
        return False
    for k, v in exp.items():
        if k == "skill" or v == "*":
            continue
        if k == "text":
            if not text_match(v, got.get("text"), exp["skill"]):
                return False
        elif got.get(k) != v:
            return False
    return True


def served_model(url):
    """The model file llama-server actually has loaded (so a run can't be mislabeled)."""
    with urllib.request.urlopen(url + "/props", timeout=30) as r:
        props = json.loads(r.read())
    return str(props.get("model_path", ""))


def ask(url, command, grammar=None, max_tokens=200, fmt="json", tries=6, msgs=None):
    """ask_once, but survive WiFi blips: wait and retry instead of recording an error."""
    for i in range(tries):
        try:
            return ask_once(url, command, grammar, max_tokens, fmt, msgs)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            if i == tries - 1:
                raise
            print(f"   (board not answering: {exc}; retrying in 20 s)", flush=True)
            time.sleep(20)


def ask_once(url, command, grammar=None, max_tokens=200, fmt="json", msgs=None):
    body = {"messages": msgs or PR.messages(command, fmt), "temperature": 0.0, "max_tokens": max_tokens, "cache_prompt": True}
    if grammar:
        body["grammar"] = grammar
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    wall = time.time() - t0
    text = out["choices"][0]["message"]["content"]
    tm = out.get("timings", {})
    return text, wall, tm


def score(cat, exp, text, fmt="json"):
    obj, problems = SS.parse_any(text, fmt)
    got = obj.get("plan", []) if isinstance(obj, dict) else []
    got = [g for g in got if isinstance(g, dict)]
    skills_ok = [g.get("skill") for g in got] == [e["skill"] for e in exp["plan"]]
    correct = (not problems) and skills_ok and all(args_match(e, g) for e, g in zip(exp["plan"], got))
    refused = any(g.get("skill") == "cannot_do" for g in got)
    return problems, skills_ok, correct, refused


def summarize(rows, model, mode, wall0=None, prompt_tokens=None):
    ok_rows = [r for r in rows if "error" not in r]
    by = defaultdict(list)
    for r in ok_rows:
        by[r["category"]].append(r)
    walls = sorted(r["wall_s"] for r in ok_rows)
    tps = sorted(r["tokens_per_s"] or 0 for r in ok_rows)
    return {
        "model": model, "mode": mode, "n": len(rows), "errors": len(rows) - len(ok_rows),
        "json_ok": sum(r["json_ok"] for r in ok_rows), "skills_ok": sum(r["skills_ok"] for r in ok_rows),
        "correct": sum(r["correct"] for r in ok_rows),
        "ood_refused": sum(r["refused"] and r["correct"] for r in by["ood"]), "ood_n": len(by["ood"]),
        "false_refusals": sum(r["refused"] for r in ok_rows if r["category"] != "ood"),
        "median_wall_s": walls[len(walls) // 2] if walls else None, "max_wall_s": walls[-1] if walls else None,
        "median_tokens_per_s": round(tps[len(tps) // 2], 2) if tps else None,
        "warmup_s": None if wall0 is None else round(wall0, 1), "system_prompt_tokens": prompt_tokens,
        "per_category": {c: {"n": len(v), "correct": sum(r["correct"] for r in v)} for c, v in by.items()},
    }


def print_summary(s):
    print()
    print(f"{s['model']} ({s['mode']}): correct {s['correct']}/{s['n'] - s['errors']}, valid JSON {s['json_ok']}, "
          f"right skills {s['skills_ok']}, out-of-domain refused {s['ood_refused']}/{s['ood_n']}, "
          f"false refusals {s['false_refusals']}; median {s['median_wall_s']} s per command "
          f"(max {s['max_wall_s']} s), {s['median_tokens_per_s']} tokens/s")
    for c, v in s["per_category"].items():
        print(f"  {c:<8} {v['correct']}/{v['n']}")


def rescore(path):
    """Score saved answers again (after a scoring fix) without asking the model again."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    fmt = d["summary"].get("format", "json")
    exp_by_cmd = {cmd: (cat, exp) for cat, cmd, exp in SETS[d["summary"].get("set", "main")]}
    for r in d["rows"]:
        if "error" in r or r["command"] not in exp_by_cmd:
            continue
        cat, exp = exp_by_cmd[r["command"]]
        problems, r["skills_ok"], r["correct"], r["refused"] = score(cat, exp, r["answer"], fmt)
        r["problems"], r["json_ok"] = problems, not problems
    old = d["summary"]
    d["summary"] = summarize(d["rows"], old["model"], old["mode"], old.get("warmup_s"), old.get("system_prompt_tokens"))
    for k in ("format", "grammar", "prompt_version", "set"):
        if k in old:
            d["summary"][k] = old[k]
    d["summary"]["rescored"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(path).write_text(json.dumps(d, indent=1), encoding="utf-8")
    print_summary(d["summary"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="label for the model the server is running")
    ap.add_argument("--url", default="http://10.247.137.108:8090")
    ap.add_argument("--grammar", action="store_true", help="Stage 3: constrain the output with the GBNF grammar")
    ap.add_argument("--only", help="only this category")
    ap.add_argument("--format", choices=["json", "compact"], default="json", help="the answer format (Stage 3)")
    ap.add_argument("--retry", action="store_true", help="if the checker finds a problem, ask once more with the problem")
    ap.add_argument("--set", choices=list(SETS), default="main", help="main = the 60 commands; holdout = 20 never used for tuning")
    ap.add_argument("--rescore", metavar="RESULTS_JSON", help="score saved answers again; no model needed")
    args = ap.parse_args()
    if args.rescore:
        return rescore(args.rescore)
    grammar = None
    if args.grammar:
        import grammar as G   # Stage 3
        grammar = G.GBNF[args.format]
    fmt = args.format
    mode = f"{fmt}-{'grammar' if grammar else 'free'}{'-retry' if args.retry else ''}-p{PR.PROMPT_VERSION}" + ("" if args.set == "main" else f"-{args.set}")
    cases = [c for c in SETS[args.set] if not args.only or c[0] == args.only]

    loaded = served_model(args.url)
    if args.model.lower() not in Path(loaded).name.lower():
        sys.exit(f"The server has {loaded!r} loaded, not {args.model!r}: start the right model first "
                 f"(python Final/llm/setup_llm.py serve {args.model}).")
    print(f"server model: {Path(loaded).name}")

    # warm up: the first request also reads the long system prompt (cached after that)
    _, wall0, tm0 = ask(args.url, "write hi on the matrix", grammar, fmt=fmt)
    print(f"warm-up (system prompt read once): {wall0:.1f} s, prompt tokens {tm0.get('prompt_n')}")

    rows = []
    for cat, cmd, exp in cases:
        try:
            text, wall, tm = ask(args.url, cmd, grammar, fmt=fmt)
        except Exception as exc:
            rows.append({"category": cat, "command": cmd, "error": repr(exc)})
            print(f"ERROR {cat:<8} {cmd[:60]}: {exc}")
            continue
        problems, skills_ok, correct, refused = score(cat, exp, text, fmt)
        first = None
        if args.retry and problems:
            first = {"answer": text, "problems": problems, "wall_s": round(wall, 2)}
            text, wall2, tm = ask(args.url, cmd, grammar, fmt=fmt,
                                  msgs=PR.retry_messages(cmd, fmt, text, problems))
            wall += wall2
            problems, skills_ok, correct, refused = score(cat, exp, text, fmt)
        row = {"category": cat, "command": cmd, "answer": text, "problems": problems,
               "json_ok": not problems, "skills_ok": skills_ok, "correct": correct, "refused": refused,
               "wall_s": round(wall, 2), "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
               "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
               "tokens_per_s": tm.get("predicted_per_second"), "first_try": first}
        rows.append(row)
        mark = "ok  " if correct else ("bad " if not problems else "JSON")
        print(f"{mark} {cat:<8} {wall:5.1f}s  {cmd[:48]:<48} -> {text.strip()[:110]}")

    summary = summarize(rows, args.model, mode, wall0, tm0.get("prompt_n"))
    summary["retries"] = sum(1 for r in rows if r.get("first_try"))
    summary["retries_fixed"] = sum(1 for r in rows if r.get("first_try") and r.get("correct"))
    summary.update(format=fmt, grammar=bool(grammar), prompt_version=PR.PROMPT_VERSION, set=args.set,
                   served_model=Path(loaded).name)
    print_summary(summary)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"llm_bench_{args.model}_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("saved", out.name)


if __name__ == "__main__":
    main()
