"""Settings the wearer changes on the website (Stage 5.1), saved on the board in data/settings.json."""

import json
import os
import threading
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "settings.json"
DEFAULTS = {"wake_word": "hey glasses", "voice_on": True}


class Settings:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = dict(DEFAULTS)
        try:
            self.data.update(json.loads(PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    def get(self, key, default=None):
        with self.lock:
            return self.data.get(key, default)

    def update(self, **kw):
        with self.lock:
            self.data.update(kw)
            PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(PATH, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.data, indent=1))
                f.flush()
                os.fsync(f.fileno())
            return dict(self.data)
