"""Laptop test of the wake word + question engine (voice.VoiceEngine) on SYNTHETIC speech.

Speech is made with the Windows built-in voices (System.Speech via PowerShell), 16 kHz mono,
into Final/voice/test_audio/ (gitignored). Then:
  positives  "<wake word>, <question>": must wake, and the transcript should contain the question's key words;
             also with background noise added;
  negatives  ordinary sentences and sound-alikes: must NOT wake;
  speed      seconds of computer time per second of audio (the board must keep up live).
Real voices and the real webcam mic are tested on the board.

    .venv/Scripts/python Final/testing/test_voice_synth.py [--wake "hey glasses"]
"""
import argparse
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "smart-glasses" / "python"))
import voice as V  # noqa: E402

AUDIO = ROOT / "voice" / "test_audio"
MODEL = ROOT / "voice" / "models" / "vosk-model-small-en-us-0.15"
VOICES = ["Microsoft David Desktop", "Microsoft Zira Desktop"]
RATES = [-2, 0, 2]
QUESTIONS = [("what is in front of me", ["front"]), ("what is the yaw", ["yaw"]),
             ("say hello", ["hello"]), ("turn on the light", ["light"])]
NEGATIVES = ["I need my glasses to read", "hey there how are you", "these classes are really hard",
             "the glasses are on the table", "hey what is going on", "pass me the salt please",
             "hey classes", "hey grasses", "glass of water please", "can you hand me those glasses"]


def speak(text, path, voice, rate):
    ps = f"""Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('{voice}'); $s.Rate = {rate}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile('{path}', $fmt)
$s.SpeakSsml('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US"><break time="800ms"/>{text}<break time="1500ms"/></speak>')
$s.Dispose()"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True)


def load(path, noise_db=None, rng=np.random.default_rng(0)):
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    x = np.concatenate([x, np.zeros(V.RATE * 2, np.float32)])          # 2 s of quiet after
    if noise_db is not None:                                            # background noise at this SNR
        p = np.mean(x[np.abs(x) > 300] ** 2) if np.any(np.abs(x) > 300) else 1.0
        x = x + rng.normal(0, np.sqrt(p / 10 ** (noise_db / 10)), len(x))
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def run(engine, audio):
    events, t0 = [], time.time()
    for i in range(0, len(audio), V.CHUNK):
        events += engine.feed(audio[i:i + V.CHUNK])
    return events, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wake", default="hey glasses")
    args = ap.parse_args()
    AUDIO.mkdir(parents=True, exist_ok=True)
    model = V.Model(str(MODEL))
    print("wake word check:", V.check_wake_word(model, args.wake) or "fine")
    pos, neg = [], []
    for voice in VOICES:
        for rate in RATES:
            for q, keys in QUESTIONS:
                f = AUDIO / f"pos_{voice.split()[1]}_{rate}_{q.replace(' ', '_')}.wav"
                if not f.exists():
                    speak(f'{args.wake}, <break time="400ms"/> {q}', f, voice, rate)
                pos.append((f, keys))
            for j, s in enumerate(NEGATIVES):
                f = AUDIO / f"neg_{voice.split()[1]}_{rate}_{j}.wav"
                if not f.exists():
                    speak(s, f, voice, rate)
                neg.append((f, s))
    total_audio = total_cpu = 0.0
    for noise in (None, 20, 10):
        woke = right = 0
        for f, keys in pos:
            engine = V.VoiceEngine(model, args.wake)
            audio = load(f, noise)
            ev, cpu = run(engine, audio)
            total_audio += len(audio) / 2 / V.RATE
            total_cpu += cpu
            q = [t for k, t in ev if k == "question"]
            woke += any(k == "wake" for k, _ in ev)
            right += bool(q) and all(k in q[0] for k in keys)
        false = 0
        heard = []
        for f, s in neg:
            engine = V.VoiceEngine(model, args.wake)
            ev, _ = run(engine, load(f, noise))
            if any(k == "wake" for k, _ in ev):
                false += 1
                heard.append(s)
        label = "clean" if noise is None else f"noise SNR {noise} dB"
        print(f"{label:<16} woke {woke}/{len(pos)}, question right {right}/{len(pos)}; "
              f"false wakes {false}/{len(neg)}" + (f" ({'; '.join(sorted(set(heard)))})" if heard else ""))
    print(f"speed: {total_cpu / total_audio:.3f} s of computer time per s of audio on the laptop")


if __name__ == "__main__":
    main()
