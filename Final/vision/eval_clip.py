"""Evaluate the CLIP-style models on Hudson's test photos (accuracy on the laptop; the same model files run on the board).

    .venv/Scripts/python Final/vision/eval_clip.py
For each model:
  - top-1 / top-3 accuracy on the 30 objects (labels.ACCEPT says what counts as right);
  - for every confidence threshold t ("answer only if the top probability >= t, else say I'm not sure"):
      objects named right, objects named WRONG (confidently wrong: the dangerous case),
      objects "not sure", junk photos "not sure" (right) or named (wrong);
  - the chosen threshold: the best score = right - 2 x (confidently wrong + junk named),
    because for a blind user a wrong answer costs more than "I'm not sure".
Results: Final/results/vision_clip_<model>.json (+ every photo's top 3).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "smart-glasses" / "python"))   # the board's own clip_model.py
import labels as L  # noqa: E402
from clip_model import ClipNamer  # noqa: E402

RESULTS = HERE.parent / "results"
THRESHOLDS = [round(t, 2) for t in np.arange(0.0, 0.96, 0.05)]
WRONG_COST = 2.0


def photos():
    """(label, path) for every readable photo; empty/broken files are skipped and listed."""
    out, skipped = [], []
    for d in sorted((HERE / "photos").iterdir()):
        if d.is_dir():
            for f in sorted(d.glob("*.jpg")):
                try:
                    Image.open(f).verify()
                    out.append((d.name, f))
                except Exception:
                    skipped.append(f"{d.name}/{f.name}")
    if skipped:
        print(f"skipped {len(skipped)} unreadable photos: {skipped}")
    return out


def sweep(rows):
    table = []
    for t in THRESHOLDS:
        obj = [r for r in rows if not r["junk"]]
        junk = [r for r in rows if r["junk"]]
        right = sum(r["conf"] >= t and r["right"] for r in obj)
        wrong = sum(r["conf"] >= t and not r["right"] for r in obj)
        junk_named = sum(r["conf"] >= t for r in junk)
        table.append({"t": t, "objects_right": right, "objects_wrong": wrong, "objects_not_sure": len(obj) - right - wrong,
                      "junk_not_sure": len(junk) - junk_named, "junk_named": junk_named,
                      "score": right - WRONG_COST * (wrong + junk_named)})
    return table


def evaluate(name):
    d = HERE / "models" / name
    m = ClipNamer(name, d / "onnx" / "vision_model.onnx", HERE / "vocab.json", HERE / f"text_embeds_{name}.npy")
    rows, times = [], []
    for label, f in photos():
        rgb = np.asarray(Image.open(f).convert("RGB"))
        t0 = time.time()
        top = m.top(rgb, 3)
        times.append(time.time() - t0)
        junk = label.startswith("junk_")
        acc = set(L.ACCEPT.get(label, []))
        rows.append({"photo": f"{label}/{f.name}", "label": label, "junk": junk,
                     "top3": [[k, s, round(p, 4)] for k, s, p in top], "conf": top[0][2],
                     "right": (not junk) and top[0][0] in acc, "right_top3": (not junk) and any(k in acc for k, _, _ in top)})
    obj = [r for r in rows if not r["junk"]]
    table = sweep(rows)
    best = max(table, key=lambda r: (r["score"], -r["t"]))
    per_label = {}
    for r in obj:
        pl = per_label.setdefault(r["label"], {"n": 0, "right": 0, "said": {}})
        pl["n"] += 1
        pl["right"] += r["right"]
        pl["said"][r["top3"][0][1]] = pl["said"].get(r["top3"][0][1], 0) + 1
    summary = {"model": name, "photos": len(rows), "objects": len(obj), "junk": len(rows) - len(obj),
               "vocabulary": len(m.vocab), "top1": round(np.mean([r["right"] for r in obj]), 3),
               "top3": round(np.mean([r["right_top3"] for r in obj]), 3),
               "laptop_ms_per_photo": round(1000 * float(np.median(times)), 1),
               "chosen_threshold": best, "wrong_cost": WRONG_COST}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"vision_clip_{name}.json").write_text(json.dumps(
        {"summary": summary, "threshold_sweep": table, "per_label": per_label, "rows": rows}, indent=1,
        default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return summary, table, per_label


if __name__ == "__main__":
    for name in ("mobileclip_s0", "clip_b32"):
        s, table, per_label = evaluate(name)
        b = s["chosen_threshold"]
        print(f"\n== {name}: {s['objects']} object photos, {s['junk']} junk, vocabulary {s['vocabulary']}")
        print(f"   top-1 {s['top1']:.0%}, top-3 {s['top3']:.0%}; laptop {s['laptop_ms_per_photo']} ms/photo")
        print(f"   chosen threshold {b['t']}: objects right {b['objects_right']}, WRONG {b['objects_wrong']}, "
              f"not sure {b['objects_not_sure']}; junk not sure {b['junk_not_sure']}/{s['junk']}")
        print("   t     right wrong notsure | junk ok named | score")
        for r in table[::2]:
            print(f"   {r['t']:.2f}  {r['objects_right']:5d} {r['objects_wrong']:5d} {r['objects_not_sure']:7d} | "
                  f"{r['junk_not_sure']:7d} {r['junk_named']:5d} | {r['score']:6.1f}")
        worst = sorted(per_label.items(), key=lambda kv: kv[1]["right"] / kv[1]["n"])[:8]
        print("   hardest:", "; ".join(f"{k} {v['right']}/{v['n']} (said {max(v['said'], key=v['said'].get)})" for k, v in worst))
