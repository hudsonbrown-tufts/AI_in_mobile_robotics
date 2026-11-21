"""What the route guide's network sees: one feature row per tracker state message.

Two inputs, both MQTT messages from the stair step tracker on the board:
  state  ~4/s  steps, up_m, down_m (metres climbed), climb (m/s), cadence_spm, terrain
  raw    5/s   50 Hz IMU rows [ax ay az (g), gx gy gz (deg/s), ...]

FeatureTracker turns them into FEATURES (below), all measured since the walk
started. The same class runs live (server.py) and offline on a saved walk log
(replay()), so training sees exactly what the live guide sees.

Heading from the ankle IMU:
  - "up" = the accelerometer low-passed over about 1 s (at rest it reads +1 g
    pointing up). The shin swings while walking, but averaged over a stride
    the low-passed vector still points about up.
  - gyro bias: estimated while the leg is still (slow average), subtracted.
  - turn rate = (gyro - bias) . up_unit, in deg/s. Positive = counter-clockwise
    seen from above = a LEFT turn (right-hand rule about "up").
  - heading = turn rate integrated over time. The swing of the shin is about
    a sideways axis (nearly perpendicular to "up"), so it mostly cancels out
    over each stride; the net heading change is the turning.
  - total turning = |turn rate| integrated only while it's above 15 deg/s:
    it only goes up, so it's a progress measure that left/right turns don't cancel.

Walk logs (server.py writes them, one JSON object per line):
  {"e": "raw",   "t": time, "seq": n, "rows": [[12 values], ...]}
  {"e": "state", "t": time, "msg": {...tracker state...}}
  {"e": "start", "t": time, "mode": "demo"/"dagger"}
  {"e": "label", "t": time, "k": route step Hudson says he's on (from his taps)}
  {"e": "shown", "t": time, "k": route step the model was showing}
  {"e": "stop",  "t": time}
"""

import json
from collections import deque

import numpy as np

FEATURES = ["steps", "up_m", "down_m", "heading_deg", "turn_total_deg", "cadence", "climb",
            "turn_rate_1s", "heading_change_3s"]
N_FEATURES = len(FEATURES)

SAMPLE_HZ = 50
GRAVITY_TAU_S = 1.0
BIAS_RATE = 0.05            # how fast the bias follows the still-gyro average (per row)
# "Still" = the gyro is STEADY, not near 0: this MPU-6050 reads gx = +47 deg/s
# at rest (measured 2026-11-21), so a "gyro near 0" test never fired. Over the
# last 0.5 s every gyro axis varies by less than STILL_STD_DPS and |accel| is
# within STILL_G of 1 g.
STILL_STD_DPS = 2.0
STILL_G = 0.08
STILL_ROWS = 25             # 0.5 s
TURN_COUNT_DPS = 15.0       # only faster turning counts toward the total turning
MAX_GAP_ROWS = 10           # a bigger hole in the raw rows: don't integrate across it


class Accumulator:
    """A tracker total (steps, up_m, down_m) since the walk started, surviving board resets."""

    def __init__(self):
        self.total = 0.0
        self.last = None

    def update(self, value):
        if value is None:
            return
        value = float(value)
        if self.last is not None:
            delta = value - self.last
            if delta < -0.5:            # the board was reset / restarted: it counts from 0 again
                delta = value
            self.total += max(0.0, delta)
        self.last = value


class FeatureTracker:
    def __init__(self):
        self.gravity = None
        self.bias = np.zeros(3)
        self.bias_known = False
        self.recent_gyro = deque(maxlen=STILL_ROWS)
        self.recent_accn = deque(maxlen=STILL_ROWS)
        self.heading = 0.0
        self.turn_total = 0.0
        self.turn_smooth = 0.0
        self.expected_seq = None
        self.recent_rate = deque(maxlen=SAMPLE_HZ)          # turn rate, last 1 s
        self.recent_heading = deque(maxlen=3 * SAMPLE_HZ)   # heading, last 3 s
        self.steps = Accumulator()
        self.up = Accumulator()
        self.down = Accumulator()
        self.cadence = 0.0
        self.climb = 0.0
        self.terrain = "standing"
        self.state_count = 0

    # --------------------------------------------------------------- inputs
    def add_raw(self, seq, rows):
        for i, row in enumerate(rows):
            s = (seq + i) % 65536
            gap = 1 if self.expected_seq is None else (s - self.expected_seq) % 65536 + 1
            self.expected_seq = (s + 1) % 65536
            self._add_row(np.asarray(row[:6], dtype=float), gap if gap <= MAX_GAP_ROWS else 1)

    def _add_row(self, row, gap):
        acc, gyro = row[:3], row[3:6]
        dt = gap / SAMPLE_HZ
        if self.gravity is None:
            self.gravity = acc.copy()
        alpha = min(1.0, dt / GRAVITY_TAU_S)
        self.gravity += alpha * (acc - self.gravity)
        g_norm = float(np.linalg.norm(self.gravity))
        up = self.gravity / g_norm if g_norm > 0.3 else np.array([1.0, 0.0, 0.0])

        self.recent_gyro.append(gyro)
        self.recent_accn.append(abs(float(np.linalg.norm(acc)) - 1.0))
        if len(self.recent_gyro) == STILL_ROWS and max(self.recent_accn) < STILL_G:
            g = np.array(self.recent_gyro)
            if g.std(axis=0).max() < STILL_STD_DPS:            # still: the gyro average is its bias
                mean = g.mean(axis=0)
                if not self.bias_known:
                    self.bias, self.bias_known = mean, True    # first still moment: take it at once
                else:
                    self.bias += BIAS_RATE * (mean - self.bias)
        w = gyro - self.bias

        rate = float(w @ up)                                  # deg/s, + = left turn
        self.heading += rate * dt
        self.turn_smooth += min(1.0, dt / 0.3) * (rate - self.turn_smooth)
        if abs(self.turn_smooth) > TURN_COUNT_DPS:
            self.turn_total += abs(rate) * dt
        self.recent_rate.append(rate)
        self.recent_heading.append(self.heading)

    def add_state(self, msg):
        self.steps.update(msg.get("steps"))
        self.up.update(msg.get("up_m", 0.0))
        self.down.update(msg.get("down_m", 0.0))
        self.cadence = float(msg.get("cadence_spm", 0.0))
        self.climb = float(msg.get("climb", 0.0))
        self.terrain = msg.get("terrain", "level" if self.cadence > 20 else "standing")
        self.state_count += 1

    # --------------------------------------------------------------- outputs
    def snapshot(self):
        """Absolute totals now (subtract the one taken at Start to get 'since the walk started')."""
        return {"steps": self.steps.total, "up_m": self.up.total, "down_m": self.down.total,
                "heading_deg": self.heading, "turn_total_deg": self.turn_total}

    def features(self, origin):
        """Feature row (len N_FEATURES), measured since `origin` (a snapshot)."""
        now = self.snapshot()
        rate_1s = float(np.mean(self.recent_rate)) if self.recent_rate else 0.0
        change_3s = (self.recent_heading[-1] - self.recent_heading[0]) if len(self.recent_heading) > 1 else 0.0
        return np.array([
            now["steps"] - origin["steps"],
            now["up_m"] - origin["up_m"],
            now["down_m"] - origin["down_m"],
            now["heading_deg"] - origin["heading_deg"],
            now["turn_total_deg"] - origin["turn_total_deg"],
            self.cadence / 120.0,
            self.climb,
            rate_1s,
            change_3s,
        ])

    def live(self, origin):
        """Readable numbers for the web pages."""
        f = self.features(origin)
        return {"steps": round(f[0], 1), "up_m": round(f[1], 2), "down_m": round(f[2], 2),
                "heading": round(f[3]), "turn_total": round(f[4]), "cadence": round(120 * f[5]),
                "climb": round(f[6], 2), "turn_rate": round(f[7]), "terrain": self.terrain}


# ------------------------------------------------------------------- walk logs

def read_log(path):
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def replay(events):
    """A walk log -> what the network saw and what Hudson said, one row per state message after Start.

    -> dict: t (s since start), X (n, N_FEATURES), label (n,) expert route step,
       shown (n,) the step the model was showing (-1 = none), mode
    """
    tracker = FeatureTracker()
    origin, t0, mode = None, None, "demo"
    label, shown = 0, -1
    ts, xs, labels, showns = [], [], [], []
    for ev in events:
        e = ev["e"]
        if e == "raw":
            tracker.add_raw(ev["seq"], ev["rows"])
        elif e == "state":
            tracker.add_state(ev["msg"])
            if origin is not None:
                ts.append(ev["t"] - t0)
                xs.append(tracker.features(origin))
                labels.append(label)
                showns.append(shown)
        elif e == "start":
            origin, t0, mode = tracker.snapshot(), ev["t"], ev.get("mode", "demo")
            label = 0
        elif e == "label":
            label = int(ev["k"])
        elif e == "shown":
            shown = int(ev["k"])
        elif e == "stop":
            break
    return {"t": np.array(ts), "X": np.array(xs).reshape(-1, N_FEATURES), "label": np.array(labels, dtype=int),
            "shown": np.array(showns, dtype=int), "mode": mode}


def boundaries(labels):
    """Indices where the expert's route step changes: [(row, new step), ...]."""
    out = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            out.append((i, int(labels[i])))
    return out
