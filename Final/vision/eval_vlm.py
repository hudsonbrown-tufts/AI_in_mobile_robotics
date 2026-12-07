"""Evaluate a small VLM (SmolVLM, on the board's vlm-server) on Hudson's test photos.

    python Final/vision/setup_vlm.py serve smolvlm-256m [THREADS]
    .venv/Scripts/python Final/vision/eval_vlm.py --model smolvlm-256m [--threads 2]
Each photo is sent with one question; the answer is scored with labels.text_matches (whole
words from the same ACCEPT lists as the CLIP models). "nothing / unknown / not sure" = "I'm not sure".
A VLM gives no confidence number, so there is no threshold: it can only say "not sure" by itself.
Results: Final/results/vision_vlm_<model>_t<threads>.json. Time per photo is measured on the board
(the server's own timings) -- with 2 threads it is slower than the final setup would be.
"""
import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labels as L  # noqa: E402
from eval_clip import photos  # noqa: E402

QUESTION = ("What is the main object in this photo? Answer with just its name, 1 to 3 words. "
            "If there is no clear object, answer: nothing.")
NOT_SURE = re.compile(r"\b(nothing|unknown|not sure|no (clear )?object|none|unclear|can'?t tell)\b", re.IGNORECASE)


def ask(url, path):
    b64 = base64.b64encode(path.read_bytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": QUESTION}]}],
        "temperature": 0.0, "max_tokens": 16}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"].strip(), time.time() - t0, out.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=4, help="the -t the server was started with (for the record)")
    ap.add_argument("--url", default="http://10.247.137.108:8091")
    args = ap.parse_args()
    rows = []
    for label, f in photos():
        try:
            answer, wall, tm = ask(args.url, f)
        except Exception as exc:
            print("ERROR", f, exc)
            rows.append({"photo": f"{label}/{f.name}", "label": label, "error": repr(exc)})
            continue
        junk = label.startswith("junk_")
        not_sure = bool(NOT_SURE.search(answer))
        right = (not junk) and (not not_sure) and L.text_matches(answer, label)
        rows.append({"photo": f"{label}/{f.name}", "label": label, "junk": junk, "answer": answer,
                     "not_sure": not_sure, "right": right, "wall_s": round(wall, 2),
                     "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms")})
        mark = "ok " if right or (junk and not_sure) else ("-- " if not_sure else "BAD")
        print(f"{mark} {wall:5.1f}s {label:<15} -> {answer}", flush=True)
    ok = [r for r in rows if "error" not in r]
    obj = [r for r in ok if not r["junk"]]
    junk = [r for r in ok if r["junk"]]
    walls = sorted(r["wall_s"] for r in ok)
    s = {"model": args.model, "threads": args.threads, "photos": len(rows), "errors": len(rows) - len(ok),
         "objects": len(obj), "objects_right": sum(r["right"] for r in obj),
         "objects_wrong": sum(not r["right"] and not r["not_sure"] for r in obj),
         "objects_not_sure": sum(r["not_sure"] for r in obj),
         "junk": len(junk), "junk_not_sure": sum(r["not_sure"] for r in junk),
         "median_s_per_photo": walls[len(walls) // 2] if walls else None, "max_s": walls[-1] if walls else None,
         "question": QUESTION}
    s["score"] = s["objects_right"] - 2 * (s["objects_wrong"] + (s["junk"] - s["junk_not_sure"]))
    out = HERE.parent / "results" / f"vision_vlm_{args.model}_t{args.threads}.json"
    out.write_text(json.dumps({"summary": s, "rows": rows}, indent=1), encoding="utf-8")
    print(f"\n{args.model} ({args.threads} threads): objects right {s['objects_right']}/{s['objects']}, "
          f"WRONG {s['objects_wrong']}, not sure {s['objects_not_sure']}; junk not sure {s['junk_not_sure']}/{s['junk']}; "
          f"score {s['score']}; median {s['median_s_per_photo']} s/photo (max {s['max_s']})")


if __name__ == "__main__":
    main()
