"""The head-motion stream (Stage 5): 50 Hz IMU rows from the sketch, for the nod detector and its training page.

poll() is called from the main loop (every Bridge call stays in that one thread). It reads the
sketch's row buffer (get_rows: "seq;base64", 10 rows of 6 int16 per call) until it is empty.
Rows are kept for HISTORY_S seconds as numpy-friendly lists:
    accel (g, 3 axes) and gyro (deg/s, 3 axes, offset already removed by the sketch).
A gap (rows lost while python was busy, e.g. an LLM command) is counted and marked, so the
detector never treats two separate moments as one movement.
Recording: record(kind, seconds) collects the next rows into a labelled clip, saved as
data/gestures/<kind>/<time>.json.
"""

import base64
import json
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path

from arduino.app_utils import Bridge

HZ = 50
HISTORY_S = 10
ACC_LSB, GYRO_LSB = 2048.0, 16.4
GESTURE_DIR = Path(__file__).resolve().parent.parent / "data" / "gestures"


class ImuStream:
    def __init__(self, log=print):
        self.log = log
        self.rows = deque(maxlen=HISTORY_S * HZ)    # [ax, ay, az, gx, gy, gz]
        self.seq_next = None
        self.gaps = 0
        self.gap_since_last_read = False
        self.ok = False
        self.lock = threading.Lock()
        self.rec = None                              # the clip being recorded
        self.listeners = []                          # called with each new row (the detector)

    # ------------------------------------------------------------ reading
    def poll(self, max_calls=8):
        for _ in range(max_calls):
            try:
                reply = str(Bridge.call("get_rows"))
            except Exception:
                self.ok = False
                return
            if reply == "E" or ";" not in reply:
                self.ok = False
                return
            self.ok = True
            seq_s, data = reply.split(";", 1)
            raw = base64.b64decode(data) if data else b""
            n = len(raw) // 12
            seq = int(seq_s)
            if self.seq_next is not None and seq != self.seq_next and n:
                self.gaps += 1
                self.gap_since_last_read = True
                for f in self.listeners:
                    f(None)                          # tell the detector: the stream broke here
            for k in range(n):
                v = struct.unpack_from("<6h", raw, 12 * k)
                row = [v[0] / ACC_LSB, v[1] / ACC_LSB, v[2] / ACC_LSB,
                       v[3] / GYRO_LSB, v[4] / GYRO_LSB, v[5] / GYRO_LSB]
                with self.lock:
                    self.rows.append(row)
                    if self.rec is not None:
                        self.rec["rows"].append([round(x, 4) for x in row])
                for f in self.listeners:
                    f(row)
            if n:
                self.seq_next = seq + n
            self._check_recording()
            if n < 10:                               # the sketch's buffer is empty
                return

    def recent(self, seconds=4.0):
        with self.lock:
            return list(self.rows)[-int(seconds * HZ):]

    # ------------------------------------------------------------ recording clips
    def record(self, kind, seconds):
        """Start a clip (called from a web thread); returns an Event that is set when it's saved."""
        done = threading.Event()
        with self.lock:
            if self.rec is not None:
                return None
            self.rec = {"kind": kind, "rows": [], "want": int(seconds * HZ), "gaps_at_start": self.gaps,
                        "t": time.strftime("%Y%m%d_%H%M%S"), "done": done, "path": None}
        return done

    def _check_recording(self):
        with self.lock:
            rec = self.rec
            if rec is None or len(rec["rows"]) < rec["want"]:
                return
            self.rec = None
        folder = GESTURE_DIR / rec["kind"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{rec['t']}.json"
        clip = {"kind": rec["kind"], "hz": HZ, "rows": rec["rows"][:rec["want"]],
                "gaps": self.gaps - rec["gaps_at_start"], "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(path, "w", encoding="utf-8") as f:     # write and force onto storage (photo lesson)
            f.write(json.dumps(clip))
            f.flush()
            os.fsync(f.fileno())
        rec["path"] = path
        rec["done"].path = path
        rec["done"].gaps = clip["gaps"]
        rec["done"].set()
        self.log(f"gesture clip saved: {rec['kind']} {len(clip['rows'])} rows ({clip['gaps']} gaps)")
