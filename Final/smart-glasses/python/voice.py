"""Wake word + spoken questions (Stage 5.1), fully offline with Vosk (vosk-model-small-en-us-0.15).

VoiceEngine (testable on the laptop with WAV files) takes 16 kHz mono 16-bit audio chunks and runs ONE
full Vosk recognizer all the time (no grammar). Each utterance (speech between pauses) is checked:
  wake       the utterance STARTS with the exact wake phrase ("hey glasses, what is this?"), or it is ONLY
             the wake phrase with its first word blurred ("a glasses" / "the glasses" in noise).
             "the glasses are on the table" or "hey classes" do not wake it.
  question   the words after the wake phrase in the same utterance, or else the next utterance
             (up to NO_SPEECH_S of silence, MAX_QUESTION_S in all).
Any wake word works at once (nothing is trained). Measured on synthetic speech
(Final/testing/test_voice_synth.py) this beat a grammar-limited recognizer (fewer false wakes, and
Vosk's grammar mode crashed now and then).
Events (returned by feed()): ("wake", None), ("question", text) -- text "" if nothing was understood.

Voice (the board) reads the webcam's microphone with arecord in a thread and puts the events in a
queue for main.py (every Bridge call stays in the main thread). Audio is never saved. While
`paused` (the glasses are answering) the microphone is still read, but nothing is listened for.
"""

import json
import re
import subprocess
import threading
import time
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

RATE = 16000
CHUNK = 4000                       # bytes = 0.125 s of 16-bit mono audio
MAX_QUESTION_S = 8.0
NO_SPEECH_S = 5.0
APP = Path(__file__).resolve().parent.parent
MODEL_DIR = APP / "models" / "vosk-model-small-en-us-0.15"
SetLogLevel(-1)


def clean_wake(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", str(text).lower())).strip()


def check_wake_word(model, wake):
    """-> list of warnings ([] = fine). Every word must be in the model's vocabulary."""
    words = clean_wake(wake).split()
    problems = []
    if not words:
        return ["type a wake word"]
    if len(words) > 3:
        problems.append("use at most 3 words")
    find = getattr(model, "vosk_model_find_word", None) or getattr(model, "find_word")   # name differs by vosk version
    missing = [w for w in words if find(w) < 0]
    if missing:
        problems.append(f"not in the speech model's vocabulary: {', '.join(missing)}")
    if len(words) == 1 and len(words[0]) < 6:
        problems.append("a short single word wakes the glasses by mistake more often; two words are safer")
    return problems


class VoiceEngine:
    def __init__(self, model, wake_word):
        self.model = model
        self.rec = KaldiRecognizer(model, RATE)
        self.set_wake_word(wake_word)
        self.mode = "listening"
        self.q_start = 0.0
        self.t = 0.0                               # seconds of audio fed so far (the engine's clock)

    def set_wake_word(self, wake):
        self.wake = clean_wake(wake)
        self.wake_words = self.wake.split()

    def match_wake(self, text):
        """-> None (no wake) or the rest of the utterance after the wake phrase ("" if none)."""
        words = clean_wake(text).split()
        n = len(self.wake_words)
        if not n or len(words) < n:
            return None
        if words[:n] == self.wake_words:                         # exact wake phrase at the start
            return " ".join(words[n:])
        if n >= 2 and len(words) == n and words[1:] == self.wake_words[1:] and len(words[0]) <= 4:
            return ""                                            # only the wake phrase, first word blurred
        return None

    def _utterance(self, text):
        if self.mode == "listening":
            rest = self.match_wake(text)
            if rest is None:
                return []
            if rest:                                             # "hey glasses what is this" in one go
                return [("wake", None), ("question", rest)]
            self.mode, self.q_start = "question", self.t
            return [("wake", None)]
        if text:                                                 # the question
            self.mode = "listening"
            return [("question", text)]
        return []

    def feed(self, chunk):
        """Feed audio; returns a list of events."""
        self.t += len(chunk) / (2 * RATE)
        events = []
        if self.rec.AcceptWaveform(chunk):                       # Vosk heard the end of an utterance
            events = self._utterance(json.loads(self.rec.Result()).get("text", ""))
        if self.mode == "question" and not events:
            waited = self.t - self.q_start
            partial = json.loads(self.rec.PartialResult()).get("partial", "")
            if waited > MAX_QUESTION_S or (not partial and waited > NO_SPEECH_S):
                self.mode = "listening"
                final = json.loads(self.rec.FinalResult()).get("text", "")
                events = [("question", final)]
        return events

    def stop_question(self):
        self.mode = "listening"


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
        self.model = None
        self.level = 0
        threading.Thread(target=self._run, daemon=True).start()

    def set_wake_word(self, wake):
        if self.engine:
            self.engine.set_wake_word(wake)

    def check(self, wake):
        return check_wake_word(self.model, wake) if self.model else ["the speech model isn't loaded yet"]

    def _run(self):
        if not MODEL_DIR.exists():
            self.state = "no speech model (run Final/voice/setup_voice.py)"
            return
        t0 = time.time()
        self.model = Model(str(MODEL_DIR))
        self.engine = VoiceEngine(self.model, self.settings.get("wake_word"))
        self.log(f"voice: model loaded in {time.time() - t0:.1f} s; wake word {self.engine.wake!r}")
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
                    samples = memoryview(chunk).cast("h")
                    self.level = max(abs(s) for s in samples[::8]) if len(samples) else 0
                    if not self.settings.get("voice_on", True) or self.paused:
                        self.state = "off" if not self.settings.get("voice_on", True) else "busy (not listening)"
                        self.engine.stop_question()
                        continue
                    self.state = (f"listening for {self.engine.wake!r}" if self.engine.mode == "listening"
                                  else "recording the question")
                    for ev in self.engine.feed(chunk):
                        self.events.put(ev)
            finally:
                proc.kill()
            self.state = "microphone stopped; restarting"
            time.sleep(2)
