"""Laptop test of the Stage 1 fixed command parser (no board needed).

    .venv/Scripts/python Final/testing/test_fixed_commands.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "smart-glasses" / "python"))
import fixed_commands as F  # noqa: E402

CASES = [
    ('Type "Hi" on the LED matrix and then send back on MQTT on topic fred message "I am done"',
     [{"skill": "matrix_text", "text": "Hi"}, {"skill": "reply", "text": "I am done", "topic": "fred"}]),
    ("write Hi on the LED matrix and then tell me over MQTT that it is done",
     [{"skill": "matrix_text", "text": "Hi"}, {"skill": "reply", "text": "I am done"}]),
    ('show "Hello Fred, how are you?" on the matrix',
     [{"skill": "matrix_text", "text": "Hello Fred, how are you?"}]),
    ("Display smart glasses on the led matrix and let me know when you're finished",
     [{"skill": "matrix_text", "text": "smart glasses"}, {"skill": "reply", "text": "I am done"}]),
    ("put “ok” onto the matrix and reply with message 'finished!'",
     [{"skill": "matrix_text", "text": "ok"}, {"skill": "reply", "text": "finished!"}]),
    ("/status", [{"skill": "status"}]),
    ("status", [{"skill": "status"}]),
    ("make me a sandwich", None),
    ("", None),
    ("what is the yaw?", None),
]

bad = 0
for cmd, want in CASES:
    got = F.parse(cmd)
    ok = (got == want) if want is not None else (got[0]["skill"] == "cannot_do")
    bad += not ok
    print(("ok  " if ok else "FAIL"), repr(cmd)[:70], "->", got if not ok or want is None else "")
print(f"{len(CASES) - bad}/{len(CASES)} passed")
sys.exit(1 if bad else 0)
