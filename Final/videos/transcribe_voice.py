"""Transcribe "Voice Recording.m4a" with Vosk (word times) -> data/voice_words.json, and print it
split at pauses, to find each part and its last take (SECTIONS in make_transformer_movie.py)."""
import json, subprocess, sys, wave
import imageio_ffmpeg
from vosk import Model, KaldiRecognizer, SetLogLevel

SetLogLevel(-1)
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
src = HERE + "/Voice Recording.m4a"
wav = HERE + "/data/voice16k.wav"
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", wav], check=True)
model = Model(HERE + "/../voice/models/vosk-model-small-en-us-0.15")
rec = KaldiRecognizer(model, 16000)
rec.SetWords(True)
words = []
with wave.open(wav) as w:
    while True:
        data = w.readframes(4000)
        if not data:
            break
        if rec.AcceptWaveform(data):
            words += json.loads(rec.Result()).get("result", [])
    words += json.loads(rec.FinalResult()).get("result", [])
json.dump(words, open(HERE + "/data/voice_words.json", "w"))
__import__("os").remove(wav)
# print lines split at pauses > 0.8 s
line, last = [], None
for wd in words:
    if last is not None and wd["start"] - last > 0.8:
        print(f"[{line[0]['start']:6.1f}-{line[-1]['end']:6.1f}] " + " ".join(x["word"] for x in line))
        line = []
    line.append(wd)
    last = wd["end"]
if line:
    print(f"[{line[0]['start']:6.1f}-{line[-1]['end']:6.1f}] " + " ".join(x["word"] for x in line))
