"""Runs the trained nod detector on the live head-motion stream (Stage 5).

- Every row from imu_stream goes through gesture.Live; a detection is remembered (for the training
  page's "try it" light and beep) and, if `enabled`, main.py turns it into: identify -> say it
  (no LLM, so it's fast).
- reload() picks up a newly trained model (gesture.MODEL_PATH) at once.
- The nod action is ON by default once a model exists; the training page can switch it off
  (so test nods while practising don't make the glasses talk).
"""

import threading
import time
from collections import deque

import gesture


class NodControl:
    def __init__(self, stream, log=print):
        self.log = log
        self.lock = threading.Lock()
        self.live = None
        self.model = None
        self.enabled = True
        self.events = deque(maxlen=20)        # times of recent detections
        self.event_id = 0
        self.pending = False                  # a detection main.py hasn't acted on yet
        self.reload()
        stream.listeners.append(self.on_row)

    def reload(self):
        det, model = gesture.load_detector()
        with self.lock:
            self.live = gesture.Live(det) if det else None
            self.model = model
        if model:
            cv = model["cross_validation"][model["chosen"]]
            self.log(f"nod detector: {model['chosen']} ({cv['caught']}/{cv['nods']} nods, {cv['false_per_min']} false/min held out)")

    def on_row(self, row):
        with self.lock:
            if self.live is None:
                return
            if self.live.add(row):
                self.event_id += 1
                self.events.append(time.time())
                self.pending = True
                self.log("nod detected")

    def take(self):
        """True once per detection (main.py calls it every loop)."""
        with self.lock:
            p, self.pending = self.pending, False
            return p

    def status(self):
        with self.lock:
            m = self.model
            return {"model": None if not m else {"chosen": m["chosen"], "trained": m["trained"],
                                                 "cross_validation": m["cross_validation"], "clips": m["clips"]},
                    "enabled": self.enabled, "event_id": self.event_id,
                    "score": round(float(self.live.last_score), 3) if self.live else None,
                    "threshold": getattr(self.live.det, "threshold", None) if self.live else None}
