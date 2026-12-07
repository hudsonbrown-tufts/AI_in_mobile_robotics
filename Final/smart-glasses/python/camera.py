"""The glasses' webcam (Stage 4).

- Found by name, not number: the device numbers change with what's plugged in
  (Stage 0: the webcam was /dev/video0 + video1, the Qualcomm video encoder/decoder video2/3).
- Opened on demand, kept open while something uses it (the photo page's preview,
  identify), and closed after IDLE_CLOSE_S without use.
- `is_open` drives the 5 mm LED (main.py): the camera never runs without the LED
  on (privacy rule, PLAN section 8).
"""

import glob
import os
import threading
import time

import cv2

IDLE_CLOSE_S = 15.0
WIDTH, HEIGHT = 640, 480


def find_device():
    """The first /dev/videoN that is a real camera (skips the Qualcomm 'venus' encoder/decoder) and gives a frame."""
    for path in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        try:
            name = open(os.path.join(path, "name")).read().strip()
        except OSError:
            continue
        if "venus" in name.lower():
            continue
        dev = "/dev/" + os.path.basename(path)
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return dev, name
    return None, None


class Camera:
    def __init__(self, log=print):
        self.log = log
        self.lock = threading.Lock()
        self.frame = None                # latest BGR frame
        self.frame_t = 0.0
        self.last_used = 0.0
        self.device = self.name = None
        self.opened_t = 0.0
        self.error = None
        self._thread = None
        self._stop = threading.Event()

    @property
    def is_open(self):
        return self._thread is not None and self._thread.is_alive()

    def use(self):
        """Mark the camera as used (opens it if needed). Returns True if a frame is (or will soon be) available."""
        self.last_used = time.time()
        if not self.is_open:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self.error is None

    def _run(self):
        dev, name = find_device()
        if dev is None:
            self.error = "no camera found (is the webcam plugged into the hub?)"
            self.log("camera: " + self.error)
            return
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.device, self.name, self.error = dev, name, None
        self.opened_t = time.time()
        self.log(f"camera: opened {dev} ({name})")
        fails = 0
        try:
            while not self._stop.is_set() and time.time() - self.last_used < IDLE_CLOSE_S:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        self.error = "the camera stopped giving pictures"
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                with self.lock:
                    self.frame, self.frame_t = frame, time.time()
        finally:
            cap.release()
            with self.lock:
                self.frame = None
            self.log("camera: closed")

    def latest(self, max_age=1.0, wait=3.0, settled_s=0.0):
        """The newest frame (a copy), waiting up to `wait` s for one; None if there is none.
        settled_s: only a frame taken at least this long after the camera opened (auto-exposure
        makes the first frames dark), for identify."""
        self.use()
        limit = time.time() + wait + settled_s
        while time.time() < limit:
            with self.lock:
                if self.frame is not None and time.time() - self.frame_t < max_age                         and self.frame_t - self.opened_t >= settled_s:
                    return self.frame.copy()
            if self.error:
                return None
            time.sleep(0.03)
        return None

    def jpeg(self, quality=75, width=None):
        frame = self.latest()
        if frame is None:
            return None
        if width and frame.shape[1] > width:
            h = int(frame.shape[0] * width / frame.shape[1])
            frame = cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def close(self):
        self._stop.set()
