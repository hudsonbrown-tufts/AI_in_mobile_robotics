"""The head-nod detector (Stage 5): trained on clips Hudson records on the /nod.html page.

Data: data/gestures/nod/*.json (2.5-3 s clips: the nod, right after a beep) and
data/gestures/normal/*.json (30 s of ordinary movement: looking around, walking, talking,
ordinary nods). Rows: 50 Hz [ax, ay, az (g), gx, gy, gz (deg/s, offset removed)].

A sliding WINDOW (1.5 s) is scored every STEP rows (0.1 s). Two detectors are compared
(the assignment asks for model comparisons):
  rule      the axis the nods move most on ("dominant axis", learned from the clips): fire if
            the window has >= K strong back-and-forth swings on it (|rate| > A deg/s).
  logistic  logistic regression on 23 movement features of the window (swings, spread,
            peaks per gyro axis, overall gyro and accel energy); fire when 2 windows in a row
            score >= P.
Each detector's settings are fitted on the training clips by: recall - FALSE_COST x false triggers
per minute (a false trigger makes the glasses talk on their own). Honest numbers come from
FOLDS-fold cross-validation over whole clips (clips are never split between train and test):
  recall = held-out nod clips where it fired; false/min = triggers on held-out normal clips.
After a detection it waits REFRACTORY_S before it can fire again.
"""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

HZ = 50
WINDOW = 75
STEP = 5
REFRACTORY_S = 2.0
STRONG = 40.0                     # deg/s: a "strong" swing for the peak / sign-change counts
FOLDS = 5
FALSE_COST = 0.5                  # score = recall - 0.5 x false triggers per minute: one false trigger
                                  # every 2 minutes costs as much as missing a quarter of the nods
GESTURE_DIR = Path(__file__).resolve().parent.parent / "data" / "gestures"
MODEL_PATH = GESTURE_DIR / "model.json"


# ------------------------------------------------------------ features
def swings(x, thr=STRONG):
    """Number of sign changes between strong excursions (a nod down-up-down-up = about 3)."""
    s = np.sign(x[np.abs(x) > thr])
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


def peaks(x, thr=STRONG):
    """Local extrema of the smoothed signal that are stronger than thr."""
    y = np.convolve(x, np.ones(3) / 3, mode="same")
    m = (np.abs(y[1:-1]) > thr) & (((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) | ((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])))
    return int(np.sum(m))


def features(w):
    acc = w[:, :3] - w[:, :3].mean(axis=0)
    gyr = w[:, 3:]
    energy = (gyr ** 2).sum(axis=0) + 1e-6
    f = []
    for i in range(3):
        g = gyr[:, i]
        f += [g.std(), g.max(), g.min(), np.ptp(g), swings(g), peaks(g)]
    mag = np.linalg.norm(gyr, axis=1)
    f += [mag.mean(), mag.max(), energy.max() / energy.sum()]
    f += list(acc.std(axis=0)) + [np.linalg.norm(acc, axis=1).max()]
    return np.array(f, dtype=float)


def windows(rows, step=STEP):
    rows = np.asarray(rows, dtype=float)
    for end in range(WINDOW, len(rows) + 1, step):
        yield end, rows[end - WINDOW:end]


def nod_windows(rows, shifts=(-8, -4, 0, 4, 8)):
    """Positive windows: centred on the strongest movement in a nod clip (+ small shifts)."""
    rows = np.asarray(rows, dtype=float)
    if len(rows) < WINDOW:
        return []
    mag = np.convolve(np.linalg.norm(rows[:, 3:], axis=1), np.ones(10) / 10, mode="same")
    c = int(np.argmax(mag))
    out = []
    for s in shifts:
        start = min(max(0, c + s - WINDOW // 2), len(rows) - WINDOW)
        out.append(rows[start:start + WINDOW])
    return out


# ------------------------------------------------------------ clips, computed once
class Clip:
    """One recorded clip with everything training needs, computed ONCE (training tries many settings
    on many folds; recomputing the features each time took 56 s on the laptop)."""

    def __init__(self, rows, nod):
        self.rows = np.asarray(rows, dtype=float)
        self.nod = nod
        wins = [w for _, w in windows(self.rows)]
        self.F = np.array([features(w) for w in wins]) if wins else np.zeros((0, 23))
        self.S = np.array([[swings(w[:, 3 + i]) for i in range(3)] for w in wins]) if wins else np.zeros((0, 3))
        self.P = np.array([np.ptp(w[:, 3:], axis=0) for w in wins]) if wins else np.zeros((0, 3))
        self.ends = np.arange(WINDOW, WINDOW + STEP * len(wins), STEP)
        pos = nod_windows(self.rows) if nod else []
        self.Fpos = np.array([features(w) for w in pos]) if pos else np.zeros((0, 23))
        self.Ppos = np.array([np.ptp(w[:, 3:], axis=0) for w in pos]) if pos else np.zeros((0, 3))


def count_fires(hits, ends, consecutive):
    """Same logic as Live, on precomputed window results: fires need `consecutive` hits in a row
    and REFRACTORY_S since the last one."""
    n_fire, run, quiet_until = 0, 0, 0
    for h, end in zip(hits, ends):
        run = run + 1 if h else 0
        if run >= consecutive and end >= quiet_until:
            n_fire += 1
            run = 0
            quiet_until = end + int(REFRACTORY_S * HZ)
    return n_fire


def evaluate(det, nods, normals):
    """-> (recall on nod clips, false triggers per minute on normal clips)."""
    rec = float(np.mean([count_fires(det.window_hits(c), c.ends, det.consecutive) > 0 for c in nods])) if nods else 0.0
    minutes = sum(len(c.rows) for c in normals) / HZ / 60
    fp = sum(count_fires(det.window_hits(c), c.ends, det.consecutive) for c in normals)
    return rec, (fp / minutes if minutes else 0.0)


# ------------------------------------------------------------ the two detectors
class RuleDetector:
    kind = "rule"
    consecutive = 1
    threshold = 0.5

    def fit(self, nods, normals):
        P = np.vstack([c.Ppos for c in nods])
        self.axis = int(np.argmax(P.mean(axis=0)))
        best = None
        for k in range(1, 7):
            for a in sorted({float(np.percentile(P[:, self.axis], q)) for q in (5, 15, 30, 50)}):
                self.k, self.a = k, a
                rec, fpm = evaluate(self, nods, normals)
                score = rec - FALSE_COST * fpm
                if best is None or score > best[0]:
                    best = (score, k, a)
        _, self.k, self.a = best
        return self

    def window_hits(self, clip):
        return (clip.S[:, self.axis] >= self.k) & (clip.P[:, self.axis] >= self.a)

    def score(self, w):                              # online: one window
        g = w[:, 3 + self.axis]
        return 1.0 if swings(g) >= self.k and np.ptp(g) >= self.a else 0.0

    def to_json(self):
        return {"kind": "rule", "axis": self.axis, "k": int(self.k), "a": round(float(self.a), 2)}

    @classmethod
    def from_json(cls, d):
        r = cls()
        r.axis, r.k, r.a = d["axis"], d["k"], d["a"]
        return r


class LogisticDetector:
    kind = "logistic"
    consecutive = 2

    def fit(self, nods, normals, epochs=600, lr=0.1, l2=1e-2):
        pos = np.vstack([c.Fpos for c in nods])
        neg = np.vstack([c.F for c in normals])
        X = np.vstack([pos, neg])
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-6
        Z = (X - self.mean) / self.std
        wt = np.where(y == 1, len(y) / (2 * max(1, len(pos))), len(y) / (2 * max(1, len(neg))))   # balanced
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        for _ in range(epochs):                      # gradient descent on the weighted log-loss
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = wt * (p - y)
            self.w -= lr * (Z.T @ g / len(y) + l2 * self.w)
            self.b -= lr * g.mean()
        best = None
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
            self.threshold = t
            rec, fpm = evaluate(self, nods, normals)
            score = rec - FALSE_COST * fpm
            if best is None or score > best[0]:
                best = (score, t)
        self.threshold = best[1]
        return self

    def probs(self, F):
        return 1 / (1 + np.exp(-(((F - self.mean) / self.std) @ self.w + self.b)))

    def window_hits(self, clip):
        return self.probs(clip.F) >= self.threshold if len(clip.F) else np.zeros(0, bool)

    def score(self, w):                              # online: one window
        return float(self.probs(features(w)[None])[0])

    def to_json(self):
        return {"kind": "logistic", "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(),
                "b": float(self.b), "threshold": self.threshold}

    @classmethod
    def from_json(cls, d):
        m = cls()
        m.mean, m.std, m.w = np.array(d["mean"]), np.array(d["std"]), np.array(d["w"])
        m.b, m.threshold = d["b"], d["threshold"]
        return m


# ------------------------------------------------------------ running a detector over the live stream
class Live:
    """Feed rows one at a time (None = a gap); add() returns True on a detection."""

    def __init__(self, det):
        self.det = det
        self.buf = deque(maxlen=WINDOW)
        self.since = 0
        self.hits = 0
        self.quiet_until = 0
        self.n = 0
        self.last_score = 0.0

    def add(self, row):
        if row is None:
            self.buf.clear()
            self.hits = 0
            return False
        self.buf.append(row)
        self.n += 1
        self.since += 1
        if len(self.buf) < WINDOW or self.since < STEP:
            return False
        self.since = 0
        s = self.det.score(np.asarray(self.buf))
        self.last_score = s
        self.hits = self.hits + 1 if s >= self.det.threshold else 0
        if self.hits >= self.det.consecutive and self.n >= self.quiet_until:
            self.hits = 0
            self.quiet_until = self.n + int(REFRACTORY_S * HZ)
            return True
        return False


# ------------------------------------------------------------ training
def load_clips():
    out = {"nod": [], "normal": []}
    for kind in out:
        folder = GESTURE_DIR / kind
        for f in sorted(folder.glob("*.json")) if folder.exists() else []:
            try:
                out[kind].append(json.loads(f.read_text(encoding="utf-8"))["rows"])
            except (ValueError, KeyError, OSError):
                continue
    return out


def train(log=print):
    raw = load_clips()
    if len(raw["nod"]) < 5 or len(raw["normal"]) < 2:
        return {"ok": False, "error": f"record at least 5 nods and 2 normal-movement clips first "
                                      f"(have {len(raw['nod'])} and {len(raw['normal'])})"}
    t0 = time.time()
    nods = [Clip(r, True) for r in raw["nod"] if len(r) >= WINDOW]
    normals = [Clip(r, False) for r in raw["normal"] if len(r) >= WINDOW]
    t_feat = time.time() - t0
    k = min(FOLDS, len(nods), len(normals))
    report = {}
    for cls in (RuleDetector, LogisticDetector):
        caught, n_nods, fps, mins = 0, 0, 0, 0.0
        for f in range(k):
            tr_n = [c for i, c in enumerate(nods) if i % k != f]
            te_n = [c for i, c in enumerate(nods) if i % k == f]
            tr_o = [c for i, c in enumerate(normals) if i % k != f]
            te_o = [c for i, c in enumerate(normals) if i % k == f]
            det = cls().fit(tr_n, tr_o)
            caught += sum(count_fires(det.window_hits(c), c.ends, det.consecutive) > 0 for c in te_n)
            n_nods += len(te_n)
            fps += sum(count_fires(det.window_hits(c), c.ends, det.consecutive) for c in te_o)
            mins += sum(len(c.rows) for c in te_o) / HZ / 60
        rec, fpm = caught / n_nods, (fps / mins if mins else 0.0)
        report[cls.kind] = {"recall": round(rec, 3), "caught": int(caught), "nods": n_nods,
                            "false_per_min": round(fpm, 2), "false": int(fps), "minutes": round(mins, 1),
                            "score": round(rec - FALSE_COST * fpm, 3)}
    best = max(report, key=lambda kk: report[kk]["score"])
    final = (RuleDetector if best == "rule" else LogisticDetector)().fit(nods, normals)
    model = {"chosen": best, "detector": final.to_json(), "cross_validation": report, "folds": k,
             "clips": {"nod": len(nods), "normal": len(normals),
                       "normal_minutes": round(sum(len(c.rows) for c in normals) / HZ / 60, 1)},
             "false_cost": FALSE_COST, "trained": time.strftime("%Y-%m-%d %H:%M:%S"),
             "seconds": round(time.time() - t0, 1), "feature_seconds": round(t_feat, 1)}
    GESTURE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=1), encoding="utf-8")
    log(f"nod model trained in {model['seconds']} s: {best} chosen; {report}")
    return {"ok": True, **model}


def load_detector():
    if not MODEL_PATH.exists():
        return None, None
    m = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    d = m["detector"]
    det = RuleDetector.from_json(d) if d["kind"] == "rule" else LogisticDetector.from_json(d)
    return det, m
