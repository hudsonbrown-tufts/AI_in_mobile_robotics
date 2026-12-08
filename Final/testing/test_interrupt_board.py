"""Run INSIDE the board's app container: does an MQTT command really cut a voice LLM call short?

    (copied to the container and run by hand; see PROGRESS.md 2026-12-08)
Starts a long voice-style plan, sets the interrupt flag after 1.5 s (as an incoming MQTT command
would), and times how fast the planner gives up. Then times a normal MQTT-style plan (3 LLM threads).
"""
import sys
import threading
import time

sys.path.insert(0, "/app/python")
import planner as P  # noqa: E402

pl = P.Planner(log=lambda m: None)
t0 = time.time()
while pl.state != "ready" and time.time() - t0 < 400:
    time.sleep(2)
print("LLM", pl.state, "after", round(time.time() - t0), "s", flush=True)
ev = threading.Event()
threading.Timer(1.5, ev.set).start()
t = time.time()
try:
    pl.plan("look at the object in front of me and tell me what it is, then say it out loud", "voice", abort=ev)
    print("NOT interrupted:", round(time.time() - t, 1), "s")
except P.Interrupted:
    print(f"interrupted after {time.time() - t:.2f} s (the flag was set at 1.5 s)")
for cmd in ("put a heart on the matrix and tell me when done", "what is the pitch? tell me over MQTT"):
    t = time.time()
    plan, how = pl.plan(cmd)
    print(f"MQTT plan in {time.time() - t:.1f} s: {how} {plan}")
