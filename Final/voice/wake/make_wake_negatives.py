"""More, and more varied, "NOT the wake word" speech (round 2 of the wake-word data).

The first detector caught "hey glasses" from new voices almost always, but woke up ~100 times an hour
on other speech: its negatives were only 50 sentences and 25 near-misses, so it learned "not these
sentences" instead of "not anything else". Here every speaker also says random sequences of 3-9
words from common_words.txt (the 10,000 most common English words, no swears), which cover almost
every speech sound. Sequences containing "hey glasses" are thrown away. Same held-out speakers
(every 9th) as make_wake_data.py.
Output: Final/voice/wake_data/clips_neg2.npz + .json (gitignored).

    .venv/Scripts/python Final/voice/wake/make_wake_negatives.py
"""
import json
import time
from pathlib import Path

import numpy as np
from piper_tts import PiperVoice, SynthesisConfig
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "wake_data"
VOICE = DATA / "piper" / "en_US-libritts_r-medium.onnx"
N_SPEAKERS = 904
PER_SPEAKER = 12
WORDS = [w for w in (HERE / "common_words.txt").read_text(encoding="utf-8").split() if w]


def main():
    voice = PiperVoice.load(str(VOICE))
    rng = np.random.default_rng(23)
    audio, meta = [], []
    t0 = time.time()
    for spk in range(N_SPEAKERS):
        split = "test" if spk % 9 == 0 else "train"
        for _ in range(PER_SPEAKER):
            while True:
                text = " ".join(rng.choice(WORDS[:5000], size=rng.integers(3, 10)))
                if "hey glasses" not in text:
                    break
            cfg = SynthesisConfig(speaker_id=spk, length_scale=float(rng.uniform(0.75, 1.35)),
                                  noise_scale=float(rng.uniform(0.4, 0.9)), noise_w_scale=float(rng.uniform(0.5, 1.1)))
            pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text, syn_config=cfg))
            y = resample_poly(np.frombuffer(pcm, np.int16).astype(np.float32), 320, 441)
            audio.append(np.clip(y, -32768, 32767).astype(np.int16))
            meta.append({"speaker": spk, "split": split, "kind": "words", "text": text})
        if spk % 100 == 0:
            print(f"speaker {spk}/{N_SPEAKERS}, {len(audio)} clips, {time.time() - t0:.0f} s", flush=True)
    lengths = np.array([len(a) for a in audio])
    np.savez_compressed(DATA / "clips_neg2.npz", audio=np.concatenate(audio), lengths=lengths)
    (DATA / "clips_neg2.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"done: {len(audio)} clips, {lengths.sum() / 16000 / 60:.1f} min of speech, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
