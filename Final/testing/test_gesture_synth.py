"""Laptop test of the nod trainer on SYNTHETIC motion (no board, no real recordings).

Fake double nods (two quick swings on one gyro axis) vs fake normal movement (head turns,
a walking rhythm, and single ordinary nods: the hard case). Checks the whole pipeline runs and
that the cross-validated numbers make sense. Uses a temporary folder, never the real data.

    .venv/Scripts/python Final/testing/test_gesture_synth.py
"""
import json
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

sys.modules["arduino"] = types.ModuleType("arduino")
_au = types.ModuleType("arduino.app_utils")
_au.Bridge = None
sys.modules["arduino.app_utils"] = _au
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "smart-glasses" / "python"))
import gesture as G  # noqa: E402

rng = np.random.default_rng(1)
HZ = 50


def base(n):
    rows = np.zeros((n, 6))
    rows[:, 2] = 1.0                                  # gravity on z
    rows[:, :3] += rng.normal(0, 0.01, (n, 3))
    rows[:, 3:] += rng.normal(0, 1.5, (n, 3))         # gyro noise, deg/s
    return rows


def swing(rows, start, axis, amp, cycles, freq):
    n = int(cycles / freq * HZ)
    t = np.arange(n) / HZ
    seg = amp * np.sin(2 * np.pi * freq * t)
    end = min(len(rows), start + n)
    rows[start:end, 3 + axis] += seg[:end - start]
    rows[start:end, 0] += 0.15 * np.sin(2 * np.pi * freq * t)[:end - start]   # the head tilting shifts gravity a bit


def nod_clip():
    rows = base(150)                                  # 3 s
    swing(rows, int(rng.uniform(0.2, 0.9) * HZ), 1, rng.uniform(80, 160), 2, rng.uniform(2.0, 3.0))
    return rows


def normal_clip():
    rows = base(1500)                                 # 30 s
    t = 0
    while t < 1400:
        what = rng.choice(["turn", "walk", "single nod", "still"], p=[0.35, 0.3, 0.2, 0.15])
        if what == "turn":
            swing(rows, t, 2, rng.uniform(40, 120) * rng.choice([-1, 1]), 0.5, rng.uniform(0.6, 1.2))
            t += int(rng.uniform(1, 2.5) * HZ)
        elif what == "walk":
            n = int(rng.uniform(3, 6) * HZ)
            tt = np.arange(min(n, 1500 - t)) / HZ
            rows[t:t + len(tt), 2] += 0.25 * np.sin(2 * np.pi * 1.9 * tt)
            rows[t:t + len(tt), 4] += 15 * np.sin(2 * np.pi * 1.9 * tt)
            t += n
        elif what == "single nod":
            swing(rows, t, 1, rng.uniform(50, 110), 1, rng.uniform(1.5, 2.5))
            t += int(rng.uniform(1.5, 3) * HZ)
        else:
            t += int(rng.uniform(1, 3) * HZ)
    return rows


with tempfile.TemporaryDirectory() as tmp:
    G.GESTURE_DIR = Path(tmp)
    G.MODEL_PATH = Path(tmp) / "model.json"
    for kind, make, n in (("nod", nod_clip, 20), ("normal", normal_clip, 8)):
        (Path(tmp) / kind).mkdir()
        for i in range(n):
            (Path(tmp) / kind / f"{i:03d}.json").write_text(json.dumps({"rows": make().round(4).tolist()}))
    t0 = time.time()
    res = G.train(log=lambda m: None)
    print(f"trained in {time.time() - t0:.1f} s; chosen: {res['chosen']}")
    for k, v in res["cross_validation"].items():
        print(f"  {k:<9} caught {v['caught']}/{v['nods']} nods, {v['false']} false triggers in {v['minutes']} min "
              f"({v['false_per_min']}/min), score {v['score']}")
    det, model = G.load_detector()
    live = G.Live(det)
    t0 = time.time()
    n = sum(live.add(list(r)) for r in normal_clip())
    print(f"live detector on a new 30 s normal clip: {n} triggers; scoring speed "
          f"{(time.time() - t0) / (1500 / G.STEP) * 1000:.2f} ms per window")
    # the live detector (row by row, on the board) must count exactly what training counted
    mismatch = 0
    for kind_det in (G.RuleDetector.from_json(model["detector"]) if model["detector"]["kind"] == "rule" else det,):
        for make in [nod_clip] * 10 + [normal_clip] * 4:
            clip = G.Clip(make(), True)
            live = G.Live(kind_det)
            n_live = sum(live.add(list(r)) for r in clip.rows)
            n_fast = G.count_fires(kind_det.window_hits(clip), clip.ends, kind_det.consecutive)
            mismatch += n_live != n_fast
    print(f"live vs training counts: {mismatch} mismatches in 14 clips")
    ok = res["cross_validation"][res["chosen"]]["recall"] >= 0.8 and mismatch == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
