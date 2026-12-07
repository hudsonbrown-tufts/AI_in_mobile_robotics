"""The photo tool's storage (Stage 4): test photos for choosing the object model (PLAN 6a).

Photos go to data/photos/<label>/<time>_<n>.jpg inside the app folder on the board
(/home/arduino/ArduinoApps/smart-glasses/data/photos; deploying never deletes them).
Labels are object names ("mug", "water bottle") or junk_* for "nothing useful"
photos (wall, floor, blurry ...), which test whether a model knows to say "I'm not sure".
Copy them to the laptop with Final/vision/pull_photos.py.
"""

import os
import re
import threading
import time
from pathlib import Path

import cv2

PHOTO_DIR = Path(__file__).resolve().parent.parent / "data" / "photos"
MAX_BURST = 10


def clean_label(label):
    s = re.sub(r"[^a-z0-9 _-]+", "", str(label).strip().lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s[:40]


class PhotoStore:
    def __init__(self, camera, log=print):
        self.camera = camera
        self.log = log
        self.lock = threading.Lock()
        self.last_burst = []

    def counts(self):
        out = {}
        if PHOTO_DIR.exists():
            for d in sorted(PHOTO_DIR.iterdir()):
                if d.is_dir():
                    n = len(list(d.glob("*.jpg")))
                    if n:
                        out[d.name] = n
        return out

    def take(self, label, count=3, gap_s=0.5):
        label = clean_label(label)
        if not label:
            return {"ok": False, "error": "type what the object is first"}
        count = max(1, min(MAX_BURST, int(count)))
        folder = PHOTO_DIR / label
        saved = []
        with self.lock:
            folder.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            for i in range(count):
                frame = self.camera.latest(max_age=0.5)
                if frame is None:
                    return {"ok": False, "error": self.camera.error or "no picture from the camera", "saved": len(saved)}
                path = folder / f"{stamp}_{i + 1}.jpg"
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    return {"ok": False, "error": "couldn't encode the picture", "saved": len(saved)}
                # write AND force it onto the storage now: 5 keyboard photos were lost (0 bytes)
                # when the board was unplugged before Linux had written them out
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
                    f.flush()
                    os.fsync(f.fileno())
                if path.stat().st_size == 0:
                    return {"ok": False, "error": "a photo came out empty; try again", "saved": len(saved)}
                saved.append(path)
                if i < count - 1:
                    time.sleep(gap_s)
            try:                                    # also make the new directory entries permanent
                fd = os.open(folder, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
            except OSError:
                pass
            self.last_burst = saved
        self.log(f"photos: {len(saved)} of {label!r}")
        return {"ok": True, "label": label, "saved": len(saved), "counts": self.counts()}

    def undo(self):
        with self.lock:
            gone = 0
            for p in self.last_burst:
                try:
                    p.unlink()
                    gone += 1
                except OSError:
                    pass
            if self.last_burst:
                try:
                    self.last_burst[0].parent.rmdir()       # only if now empty
                except OSError:
                    pass
            self.last_burst = []
        return {"ok": True, "deleted": gone, "counts": self.counts()}
