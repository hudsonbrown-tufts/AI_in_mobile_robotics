"""The board's website (Stage 4): the phone's Listen page, through App Lab's web_ui brick (port 7000).

The phone keeps http://<board>:7000 open. The page:
  - sends "listen_ping" every few seconds ({"unlocked": true} once audio was started by a tap),
    so the board knows someone is listening;
  - gets "say" messages {"id", "text"} and speaks them with the phone's own voice
    (option B of PLAN 6c), then answers "spoken" {"id"} when it has finished;
  - gets "status" messages (what the glasses are doing) and "answer" messages (the
    written history).
If nobody is listening, say() returns False and the caller shows the answer on the
matrix instead and blinks the "no audio" LED pattern.
"""

import itertools
import threading
import time

from arduino.app_bricks.web_ui import WebUI

LISTENER_TIMEOUT_S = 8.0


class Web:
    def __init__(self, log=print):
        self.log = log
        self.ui = WebUI()
        self.listeners = {}              # sid -> (last ping time, audio unlocked)
        self.spoken = set()
        self.cond = threading.Condition()
        self.ids = itertools.count(1)
        self.ui.on_message("listen_ping", self._on_ping)
        self.ui.on_message("spoken", self._on_spoken)

    def _on_ping(self, sid, data):
        with self.cond:
            self.listeners[sid] = (time.time(), bool((data or {}).get("unlocked")))

    def _on_spoken(self, sid, data):
        with self.cond:
            self.spoken.add((data or {}).get("id"))
            self.cond.notify_all()

    def listening(self):
        """How many pages are open and have audio started (a tap on Start audio)."""
        now = time.time()
        with self.cond:
            self.listeners = {s: v for s, v in self.listeners.items() if now - v[0] < LISTENER_TIMEOUT_S}
            return sum(1 for _, unlocked in self.listeners.values() if unlocked)

    def say(self, text):
        """Speak on the phone. True when a page said it was spoken; False if nobody is listening or it timed out."""
        if self.listening() == 0:
            return False
        msg_id = next(self.ids)
        self.ui.send_message("say", {"id": msg_id, "text": text})
        limit = time.time() + 4.0 + 0.09 * len(text)      # about 11 characters a second, plus slack
        with self.cond:
            while msg_id not in self.spoken:
                left = limit - time.time()
                if left <= 0:
                    self.log(f"web: no 'spoken' for {msg_id} (phone screen locked?)")
                    return False
                self.cond.wait(left)
            self.spoken.discard(msg_id)
        return True

    def answer(self, kind, text):
        """Add a line to the page's written history (spoken answers, MQTT replies, errors)."""
        self.ui.send_message("answer", {"kind": kind, "text": text, "t": time.strftime("%H:%M:%S")})

    def status(self, state):
        self.ui.send_message("status", state)

    # ------------------------------------------------------------ settings (the Listen page's Settings card)
    def add_settings_api(self, settings, voice):
        """GET /api/settings, POST /api/settings?wake_word=...&voice_on=1. A wake word with words the speech
        model doesn't know, or more than 3 words, is refused; a short single word is allowed with a warning."""
        from voice import clean_wake

        def get():
            wake = settings.get("wake_word")
            return {**settings.data, "warnings": voice.check(wake), "voice": voice.state}

        def post(wake_word: str = None, voice_on: int = None):
            if wake_word is not None:
                wake = clean_wake(wake_word)
                problems = voice.check(wake)
                fatal = [p for p in problems if not p.startswith("a short single word")]
                if fatal:
                    return {"ok": False, "error": "; ".join(fatal), **settings.data}
                settings.update(wake_word=wake)
                voice.set_wake_word(wake)
                self.log(f"settings: wake word is now {wake!r}")
            if voice_on is not None:
                settings.update(voice_on=bool(voice_on))
            return {"ok": True, **settings.data, "warnings": voice.check(settings.get("wake_word"))}

        self.ui.expose_api("GET", "/api/settings", get)
        self.ui.expose_api("POST", "/api/settings", post)

    # ------------------------------------------------------------ the photo tool (/photos.html)
    def add_photo_api(self, camera, store):
        """HTTP routes for the photo page: live preview, take a burst, undo, counts."""
        from fastapi import Response

        def preview(w: int = 480):
            jpg = camera.jpeg(quality=70, width=w)
            if jpg is None:
                return Response(content=camera.error or "no picture", status_code=503, media_type="text/plain")
            return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

        def take(label: str, count: int = 3):
            return store.take(label, count)

        def undo():
            return store.undo()

        def counts():
            return {"counts": store.counts(), "camera": camera.name, "error": camera.error}

        self.ui.expose_api("GET", "/api/preview.jpg", preview)
        self.ui.expose_api("POST", "/api/photos/take", take)
        self.ui.expose_api("POST", "/api/photos/undo", undo)
        self.ui.expose_api("GET", "/api/photos/counts", counts)

    # ------------------------------------------------------------ the nod trainer (/nod.html)
    def add_nod_api(self, stream, nod):
        """Live head motion, record clips, undo, counts, train, switch the nod action on/off."""
        import gesture
        recorded = []

        def counts():
            out = {}
            for kind in ("nod", "normal"):
                d = gesture.GESTURE_DIR / kind
                out[kind] = len(list(d.glob("*.json"))) if d.exists() else 0
            return out

        def live(seconds: float = 4.0):
            rows = stream.recent(seconds)[::2]               # 25 Hz is plenty for the plot
            return {"ok": stream.ok, "gyro": [[round(v, 1) for v in r[3:]] for r in rows],
                    "gaps": stream.gaps, **nod.status(), "counts": counts()}

        def record(kind: str, seconds: float = 3.0):
            if kind not in ("nod", "normal"):
                return {"ok": False, "error": "kind must be nod or normal"}
            seconds = max(1.0, min(60.0, seconds))
            done = stream.record(kind, seconds)
            if done is None:
                return {"ok": False, "error": "already recording"}
            if not done.wait(seconds + 6):
                return {"ok": False, "error": "no motion data from the IMU (is it plugged in?)"}
            recorded.append(done.path)
            return {"ok": True, "kind": kind, "gaps": done.gaps, "counts": counts()}

        def undo():
            if not recorded:
                return {"ok": False, "error": "nothing to undo", "counts": counts()}
            p = recorded.pop()
            try:
                p.unlink()
            except OSError:
                pass
            return {"ok": True, "deleted": p.parent.name, "counts": counts()}

        def train():
            res = gesture.train(log=self.log)
            if res.get("ok"):
                nod.reload()
            return res

        def enable(on: int = 1):
            nod.enabled = bool(on)
            return {"enabled": nod.enabled}

        self.ui.expose_api("GET", "/api/nod/live", live)
        self.ui.expose_api("POST", "/api/nod/record", record)
        self.ui.expose_api("POST", "/api/nod/undo", undo)
        self.ui.expose_api("POST", "/api/nod/train", train)
        self.ui.expose_api("POST", "/api/nod/enable", enable)
