"""Generate the "hey glasses" training speech with many voices (run once on the laptop).

Piper TTS, voice en_US-libritts_r-medium (904 speakers, from LibriTTS-R: real people's voices).
Per speaker: 3 x "hey glasses" (random speed / expressiveness / punctuation), 2 near-misses, 2
ordinary sentences. Every 9th speaker (101) is HELD OUT: never trained on, only tested, so the
test measures voices the detector has never heard.
Output: Final/voice/wake_data/clips.npz (16 kHz int16 audio + labels), gitignored.

    .venv/Scripts/python Final/voice/wake/make_wake_data.py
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
POSITIVE = ["hey glasses", "Hey glasses.", "Hey, glasses!", "hey glasses?", "Hey glasses,"]
NEAR = ["hey classes", "hey grasses", "hey glass", "hey glad", "the glasses", "these glasses", "my glasses",
        "sunglasses", "hey there", "hey guys", "hey Jesse", "hey Alexa", "okay glasses", "hey lasses",
        "hey class", "a glass", "hey kisses", "hay bales", "hey, gosh", "glasses", "hey", "hey Gracie",
        "hey Kelsey", "hey galaxies", "stay classy"]
SENTENCES = [
    "I left my glasses on the kitchen table.", "Hey, can you pass me the salt?", "Where did I put my keys?",
    "The bus is late again this morning.", "Hey, what time is it?", "These reading glasses are too strong.",
    "Let's meet after class tomorrow.", "Can you turn the music down a little?", "I think it's going to rain.",
    "Hey, how was your weekend?", "My sunglasses broke yesterday.", "Please close the door behind you.",
    "The coffee here is really good.", "Hey there, nice to see you.", "I need to buy new glasses soon.",
    "What are you doing later tonight?", "The meeting starts at three o'clock.", "She wears glasses to read.",
    "Hey, wait for me!", "Do you want to grab lunch?", "Turn left at the next corner.", "I'm almost done.",
    "That movie was really long.", "Hey guys, over here!", "Could you hold this for a second?",
    "The glass of water is on the desk.", "We should leave in five minutes.", "Hey, did you hear that?",
    "I can't find my phone anywhere.", "The store closes at nine.", "Let me check my calendar.",
    "Hey, good morning everyone.", "He cleaned his glasses with his shirt.", "It's really cold outside.",
    "Can you help me with this box?", "Hey, look at that dog!", "The class was canceled today.",
    "I'll call you back later.", "Where are the bathrooms?", "Hey, thanks for coming.",
    "Put the glasses in the dishwasher.", "Is this seat taken?", "I'm going to the library.",
    "Hey, can you hear me?", "The elevator is out of order.", "My eyes are tired from the screen.",
    "Hey, are you ready to go?", "We ran out of milk.", "Those classes are really hard this year.",
    "Excuse me, which way is the station?",
]


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(str(VOICE))
    rng = np.random.default_rng(7)
    audio, meta = [], []
    t0 = time.time()
    for spk in range(N_SPEAKERS):
        split = "test" if spk % 9 == 0 else "train"
        jobs = [("pos", POSITIVE[rng.integers(len(POSITIVE))]) for _ in range(3)]
        jobs += [("near", NEAR[rng.integers(len(NEAR))]) for _ in range(2)]
        jobs += [("sentence", SENTENCES[rng.integers(len(SENTENCES))]) for _ in range(2)]
        for kind, text in jobs:
            cfg = SynthesisConfig(speaker_id=spk, length_scale=float(rng.uniform(0.75, 1.35)),
                                  noise_scale=float(rng.uniform(0.4, 0.9)), noise_w_scale=float(rng.uniform(0.5, 1.1)))
            pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text, syn_config=cfg))
            x = np.frombuffer(pcm, np.int16).astype(np.float32)
            y = resample_poly(x, 320, 441)                                   # 22050 -> 16000 Hz
            audio.append(np.clip(y, -32768, 32767).astype(np.int16))
            meta.append({"speaker": spk, "split": split, "kind": kind, "text": text})
        if spk % 50 == 0:
            print(f"speaker {spk}/{N_SPEAKERS}, {len(audio)} clips, {time.time() - t0:.0f} s", flush=True)
    lengths = np.array([len(a) for a in audio])
    np.savez_compressed(DATA / "clips.npz", audio=np.concatenate(audio), lengths=lengths)
    (DATA / "clips.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"done: {len(audio)} clips, {lengths.sum() / 16000 / 60:.1f} min of speech, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
