"""Wake word + spoken questions (Stage 5.1 v2), fully offline.

Wake word: always "hey glasses", detected by a small TRAINED detector (wake_detector.py). It was trained
once on 803 synthetic voices and tested on 101 voices it never heard, so it works for anyone without
training on their voice (Final/voice/wake/, results/wake_word.json). The first version matched Vosk's
text against the wake phrase; that worked on test voices but poorly in real use.
Question: after the wake word, Vosk (vosk-model-small-en-us-0.15, offline) writes down the question until
it hears the end of the utterance, MAX_QUESTION_S in all, or NO_SPEECH_S without speech. Vosk only runs
then, so listening costs little CPU.

VoiceEngine (testable on the laptop with WAV files): feed() 16 kHz mono 16-bit chunks ->
events ("wake", None), ("question", text) -- text "" if nothing was understood.
Voice (the board) reads the webcam's microphone with arecord in a thread and puts the events in a
queue for main.py (every Bridge call stays in the main thread). Audio is never saved. While `paused`
(the glasses are answering) the microphone is still read, but nothing is listened for.
"""

import json
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from vosk import KaldiRecognizer, Model, SetLogLevel

from wake_detector import MODEL as WAKE_MODEL
from wake_detector import WakeDetector

WAKE_WORD = "hey glasses"
RATE = 16000
CHUNK = 4000                       # bytes = 0.125 s of 16-bit mono audio
PREROLL_S = 0.3                    # audio just before the wake fired goes to the question too
MAX_QUESTION_S = 8.0
NO_SPEECH_S = 5.0
APP = Path(__file__).resolve().parent.parent
MODEL_DIR = APP / "models" / "vosk-model-small-en-us-0.15"
SetLogLevel(-1)


class VoiceEngine:
    def __init__(self, vosk_model, detector):
        self.model = vosk_model
        self.det = detector
        self.mode = "listening"
        self.q_rec = None
        self.q_start = 0.0
        self.heard = False
        self.t = 0.0                               # seconds of audio fed so far (the engine's clock)
        self.recent = deque(maxlen=int(PREROLL_S * RATE * 2 / CHUNK) + 1)

    def feed(self, chunk):
        """Feed audio (bytes); returns a list of events."""
        self.t += len(chunk) / (2 * RATE)
        fired = self.det.feed(np.frombuffer(chunk, np.int16))   # always fed, so its timing stays continuous
        self.recent.append(chunk)
        if self.mode == "listening":
            if not fired:
                return []
            self.mode, self.q_start, self.heard = "question", self.t, False
            self.q_rec = KaldiRecognizer(self.model, RATE)
            pre = b"".join(self.recent)[-int(PREROLL_S * RATE) * 2:]
            self.q_rec.AcceptWaveform(pre)
            return [("wake", None)]
        # question mode
        if self.q_rec.AcceptWaveform(chunk):       # Vosk heard the end of an utterance
            text = json.loads(self.q_rec.Result()).get("text", "")
            if text:
                return self._done(text)
        elif json.loads(self.q_rec.PartialResult()).get("partial"):
            self.heard = True
        waited = self.t - self.q_start
        if waited > MAX_QUESTION_S or (not self.heard and waited > NO_SPEECH_S):
            return self._done(json.loads(self.q_rec.FinalResult()).get("text", ""))
        return []

    def _done(self, text):
        self.mode, self.q_rec = "listening", None
        return [("question", text.strip())]

    def stop_question(self):
        self.mode, self.q_rec = "listening", None


def find_mic():
    """ALSA device of the webcam's microphone (by name; card numbers change). Inside the App Lab
    container /proc/asound doesn't exist, so the capture devices are listed with `arecord -l`."""
    try:
        listing = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        listing = ""
    for line in listing.splitlines():
        m = re.match(r"card \d+: (\S+) \[([^\]]*)\], device (\d+): (.*)", line)
        if m and ("camera" in (m.group(1) + m.group(2)).lower() or "usb audio" in m.group(4).lower()):
            return f"plughw:CARD={m.group(1)},DEV={m.group(3)}"
    return None


class Voice:
    def __init__(self, settings, events, log=print):
        self.settings, self.events, self.log = settings, events, log
        self.state = "starting"
        self.paused = False
        self.engine = None
        self.level = 0
        threading.Thread(target=self._run, daemon=True).start()

    def score(self):
        return round(self.engine.det.last_score, 3) if self.engine else None

    def peak(self):
        return round(self.engine.det.peak(), 3) if self.engine else None

    def threshold(self):
        return self.engine.det.threshold if self.engine else self.settings.get("wake_threshold")

    def set_threshold(self, t):
        if self.engine:
            self.engine.det.threshold = float(t)

    def _run(self):
        if not MODEL_DIR.exists():
            self.state = "no speech model (run Final/voice/setup_voice.py)"
            return
        if not WAKE_MODEL.exists():
            self.state = "no wake-word model (train it: Final/voice/wake/train_wake.py)"
            return
        t0 = time.time()
        self.engine = VoiceEngine(Model(str(MODEL_DIR)), WakeDetector())
        saved = self.settings.get("wake_threshold")      # the Listen page's slider (default: the trained value)
        if saved:
            self.engine.det.threshold = float(saved)
        self.log(f"voice: models loaded in {time.time() - t0:.1f} s; wake word {WAKE_WORD!r} "
                 f"(threshold {self.engine.det.threshold})")
        while True:
            dev = find_mic()
            if dev is None:
                self.state = "no microphone (is the webcam plugged in?)"
                time.sleep(5)
                continue
            proc = subprocess.Popen(["arecord", "-q", "-D", dev, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.log(f"voice: listening on {dev}")
            try:
                while True:
                    chunk = proc.stdout.read(CHUNK)
                    if not chunk:
                        break
                    samples = np.frombuffer(chunk, np.int16)
                    self.level = int(np.abs(samples).max()) if len(samples) else 0
                    if not self.settings.get("voice_on", True) or self.paused:
                        self.state = "off" if not self.settings.get("voice_on", True) else "busy (not listening)"
                        self.engine.stop_question()
                        continue
                    self.state = (f"listening for {WAKE_WORD!r}" if self.engine.mode == "listening"
                                  else "recording the question")
                    for ev in self.engine.feed(chunk):
                        self.events.put(ev)
            finally:
                proc.kill()
            self.state = "microphone stopped; restarting"
            time.sleep(2)
