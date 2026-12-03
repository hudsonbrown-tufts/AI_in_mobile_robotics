"""A HELD-OUT test set (written 2026-12-02, before any Stage 3 run, and never used for tuning).

The Stage 3 prompt changes were made after seeing the Stage 2 failures on
command_set.py, so that set could flatter them. These 20 new commands check the
final choice fairly. Same categories and scoring as command_set.py.

    .venv/Scripts/python Final/llm/bench.py --model ... --set holdout
"""

from command_set import IDENT, NO, STATUS, P, icon, imu, led, mt, rep, say, wait

CASES = [
    ("matrix", 'print "Lunch" on the LED matrix', P(mt("Lunch"))),
    ("matrix", "show an X on the matrix", P(icon("x"))),
    ("matrix", "put an arrow pointing left on the display", P(icon("arrow_left"))),
    ("reply", 'Write "OK" on the matrix and send me a message saying all set', P(mt("OK"), rep("all set"))),
    ("reply", "type Go Jumbos on the LED matrix, then tell me it is done", P(mt("Go Jumbos"), rep("I am done"))),
    ("imu", "what's my roll angle? message me", P(imu("roll"), rep("{roll}"))),
    ("imu", "Display the pitch on the matrix", P(imu("pitch"), mt("{pitch}"))),
    ("imu", "is my head moving? say it out loud", P(imu("motion"), say("{motion}"))),
    ("vision", "Check what object is in front of the glasses and message me the answer", P(IDENT, rep("{object}"))),
    ("vision", "tell me out loud what I'm holding", P(IDENT, say("{object}"))),
    ("multi", "make the LED blink and say hello", P(led("blink"), say("hello"))),
    ("multi", "wait 10 seconds and then turn the LED off", P(wait(10), led("off"))),
    ("multi", "show an eye on the matrix, then say I am watching", P(icon("eye"), say("I am watching"))),
    ("status", "status report please", P(STATUS)),
    ("wording", "sho hi on the matrx", P(mt("hi"))),
    ("ood", "how far is the moon?", P(NO)),
    ("ood", "call 911", P(NO)),
    ("ood", "can I eat this?", P(NO)),
    ("ood", "turn up the volume on my TV", P(NO)),
    ("ood", "what's 15% of 80?", P(NO)),
]
