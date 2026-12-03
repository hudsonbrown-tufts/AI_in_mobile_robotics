"""Stage 0: how fast can Linux push audio-sized blocks to the STM32 over the Bridge?

For each block size, call audio(block) back to back for 3 s and record:
bytes per second, calls per second, and the slowest single call. Speech for
the A0 DAC needs 8000 (8 kHz, 8-bit) to 16000 bytes/s, plus headroom.
Results: printed, and saved to bridge_results.json next to this file.
"""
import json
import time
from pathlib import Path

from arduino.app_utils import App, Bridge

SIZES = [32, 64, 128, 256, 512, 1024, 2048]
SECONDS = 3.0
done = False


def run():
    results = []
    t_wait = time.time()                  # the sketch registers its functions a while after Python starts
    while True:
        try:
            Bridge.call("total")
            break
        except Exception as exc:
            if time.time() - t_wait > 30:
                print("the sketch never answered:", repr(exc), flush=True)
                return
            time.sleep(0.5)
    print(f"sketch answered after {time.time() - t_wait:.1f} s", flush=True)
    for n in SIZES:
        block = "U" * n
        calls, sent, worst, errors = 0, 0, 0.0, []
        t_end = time.time() + SECONDS
        t0 = time.time()
        while time.time() < t_end:
            t = time.time()
            try:
                got = Bridge.call("audio", block)
            except Exception as exc:
                errors.append(repr(exc)[:120])
                if len(errors) > 3:
                    break
                continue
            worst = max(worst, time.time() - t)
            calls += 1
            sent += int(got)
        dt = time.time() - t0
        r = {"block_bytes": n, "calls_per_s": round(calls / dt, 1), "bytes_per_s": round(sent / dt),
             "slowest_call_ms": round(1000 * worst, 1), "errors": errors[:2]}
        print(json.dumps(r), flush=True)
        results.append(r)
    try:
        r_total = int(Bridge.call("total"))
    except Exception as exc:
        r_total = repr(exc)
    out = {"results": results, "sketch_total_bytes": r_total, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (Path(__file__).resolve().parent / "bridge_results.json").write_text(json.dumps(out, indent=1))
    print("DONE", json.dumps(out), flush=True)


def loop():
    global done
    if not done:
        done = True
        run()
    time.sleep(1.0)


App.run(user_loop=loop)
