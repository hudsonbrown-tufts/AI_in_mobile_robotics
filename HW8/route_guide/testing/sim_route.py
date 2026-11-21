"""Synthetic walks of a test route, for testing the route guide without walking it.

Makes N walk logs exactly like server.py records them (raw rows, tracker state
messages, Hudson's taps with a human delay) for the route below. The IMU comes
from the stair step tracker's synthetic walker (testing/synth.py, imported,
not changed), with left/right turns added. The state messages come from the
tracker's real board code (stepnet.py) with a trained tracker model.

    .venv/Scripts/python HW8/route_guide/testing/sim_route.py --model <tracker model json>
    .venv/Scripts/python HW8/route_guide/train_policy.py --route sim --no-install

--model: a stair step tracker model WITH a climb head, e.g. the one trained on
the tracker's synthetic data, or the installed one after real stairs training.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import settings  # noqa: E402  (puts the tracker on the path)
import route as R  # noqa: E402

sys.path.insert(0, str(settings.TRACKER_DIR / "testing"))
import synth  # noqa: E402  (the tracker's synthetic walker)
import stepnet as S  # noqa: E402

FS = synth.FS
SIM_ROUTE = [{"type": "walk", "count": 12}, {"type": "turn", "dir": "left"},
             {"type": "stairs", "dir": "down", "count": 16}, {"type": "turn", "dir": "right"},
             {"type": "walk", "count": 8}, {"type": "turn", "dir": "left"},
             {"type": "stairs", "dir": "up", "count": 16}, {"type": "walk", "count": 6}]


def segment_parts(seg, rng):
    """One route step -> (kind, strides, rate, length, yaw deg/s, climb) pieces."""
    pace = rng.uniform(0.88, 0.98)
    if seg["type"] == "walk":
        strides = max(1, int(round(seg["count"] / 2)))
        return [("walk", strides, pace, 1.35, 0.0, 0.0)]
    if seg["type"] == "stairs":
        f = synth.STAIR_RATES[seg["dir"]][int(rng.integers(2))]
        return [("stairs", max(1, seg["count"] // 2), f, 2 * synth.RUN_M, 0.0, 1.0 if seg["dir"] == "up" else -1.0)]
    if seg["type"] == "turn":
        angle = {"left": 90.0, "right": -90.0, "around": 180.0}[seg["dir"]] * rng.uniform(0.85, 1.1)
        f = 0.85 * pace
        return [("turn", 2, f, 0.4, angle * f / 2, 0.0)]          # 2 strides of turning: angle / (2 / f) deg/s
    return []


def timeline(segments, rng):
    """Like synth.timeline, with signed turns. -> 200 Hz arrays and the time each route step starts."""
    t_all, phi_all, f_all, amp_all, yaw_all, climb_all = [], [], [], [], [], []
    t0, phi0 = 0.0, 0.0
    starts = []

    def stand(sec):
        nonlocal t0
        n = int(sec * FS)
        t_all.append(t0 + np.arange(n) / FS)
        phi_all.append(np.full(n, phi0))
        for a in (f_all, amp_all, yaw_all, climb_all):
            a.append(np.zeros(n))
        t0 += n / FS

    stand(settings.PREROLL_S + rng.uniform(1.5, 3.0))     # Start is pressed after the pre-roll, while still standing
    for seg in segments:
        starts.append(t0)
        if seg["type"] == "arrive":
            break
        for kind, strides, f, length, yaw, climb in segment_parts(seg, rng):
            for _ in range(strides):
                rate = f * rng.uniform(0.96, 1.04)
                n = int(round(FS / rate))
                t_all.append(t0 + np.arange(n) / FS)
                phi_all.append(phi0 + np.arange(n) / n)
                f_all.append(np.full(n, rate))
                amp = np.radians(rng.uniform(24, 28)) if kind == "stairs" else synth.amp_for_length(length)
                amp_all.append(np.full(n, amp))
                yaw_all.append(np.full(n, yaw))
                climb_all.append(np.full(n, climb))
                t0 += n / FS
                phi0 += 1.0
    stand(4.0)
    cat = [np.concatenate(a) for a in (t_all, phi_all, f_all, amp_all, yaw_all, climb_all)]
    return (*cat, starts)


def make_walk(segments, ens, rng, t_base):
    t, phi, f, amp, yaw, climb, starts = timeline(segments, rng)
    readings = synth.imu_from_phase(t, phi, f, amp, yaw, rng, climb)
    rows = synth.counts_to_physical(synth.rows_counts(synth.to_counts(readings)))
    win = S.Windower()
    acc = S.StepAccumulator(ens)
    events = []
    preroll_rows = int(settings.PREROLL_S * S.SAMPLE_HZ)
    start_time = t_base + preroll_rows / S.SAMPLE_HZ
    raw_buf, raw_seq = [], 0
    # Hudson taps Next a moment after each route step ends (starts are seconds since row 0)
    label_times = [(t_base + s + rng.uniform(0.3, 1.0), k) for k, s in enumerate(starts) if k > 0]
    started = False
    for i in range(0, len(rows), 6):
        chunk = rows[i:i + 6]
        now = t_base + (i + len(chunk)) / S.SAMPLE_HZ
        if not started and now >= start_time:
            events.append({"e": "start", "t": round(now, 3), "mode": "demo"})
            events.append({"e": "label", "t": round(now, 3), "k": 0})
            started = True
        while label_times and label_times[0][0] <= now:
            lt, k = label_times.pop(0)
            events.append({"e": "label", "t": round(lt, 3), "k": k})
        if not raw_buf:
            raw_seq = i
        raw_buf.append(chunk)
        if sum(len(c) for c in raw_buf) >= 10:                    # the board sends raw rows 5 times a second
            r = np.vstack(raw_buf)
            events.append({"e": "raw", "t": round(now, 3), "seq": raw_seq % 65536,
                           "rows": [[round(float(v), 3) for v in row] for row in r]})
            raw_buf = []
        for window, new_rows, first in win.add_rows(i % 65536, chunk):
            acc.add(ens.predict(window), new_rows, first)
            s = acc.summary()
            msg = {k: s[k] for k in ("steps", "dist_m", "height_m", "up_m", "down_m", "climb", "cadence_spm",
                                     "terrain", "stairs_model")}
            events.append({"e": "state", "t": round(now, 3), "msg": msg})
    events.append({"e": "stop", "t": round(t_base + len(rows) / S.SAMPLE_HZ, 3)})
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="stair step tracker model (with a climb head)")
    ap.add_argument("--walks", type=int, default=6)
    ap.add_argument("--route", default="sim")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ens = S.StepNetEnsemble.load(Path(args.model))
    if not ens.has_climb:
        raise SystemExit("That tracker model has no climb head (stairs): use one trained with stairs.")
    data = R.save(args.route, SIM_ROUTE)
    folder = R.route_dir(args.route) / "walks"
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.glob("walk_*"):
        p.unlink()
    rng = np.random.default_rng(args.seed)
    print("Route: " + ", ".join(R.short(s) for s in data["segments"]))
    for n in range(1, args.walks + 1):
        events = make_walk(data["segments"], ens, rng, t_base=1_800_000_000.0 + 1000 * n)
        path = folder / f"walk_{n:02d}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, separators=(",", ":")) + "\n")
        last = [e for e in events if e["e"] == "state"][-1]["msg"]
        meta = {"mode": "demo", "steps": round(last["steps"], 1), "reached": len(data["segments"]),
                "K": len(data["segments"]), "arrived": True, "wrong_ticks": 0, "synthetic": True}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"  {path.name}: {len(events)} events, tracker says {last['steps']:.0f} steps, "
              f"up {last['up_m']:.1f} m, down {last['down_m']:.1f} m")


if __name__ == "__main__":
    main()
