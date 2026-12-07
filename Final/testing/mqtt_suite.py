"""End-to-end test through the real class broker (run on the laptop, board running Smart Glasses).

Sends each test command on ME193/q/hudson/cmd, like the instructor will, and
checks the board's answer (text, extra topic, and time). Also checks the
retained status message. Results are saved in Final/results/ for the write-up.

    .venv/Scripts/python Final/testing/mqtt_suite.py              # the Stage 1 cases once
    .venv/Scripts/python Final/testing/mqtt_suite.py --repeat 5   # repeatability
"""

import argparse
import json
import queue
import re
import time
from pathlib import Path

import paho.mqtt.client as mqtt
from paho.mqtt.subscribeoptions import SubscribeOptions

BROKER, PORT = "test.mosquitto.org", 8080
CMD = "ME193/q/hudson/cmd"
STATUS = "ME193/q/hudson/status"
RESULTS = Path(__file__).resolve().parents[1] / "results"

# (name, command, what the reply must contain (None = no reply expected), extra topic that must also get it)
STAGE1 = [
    ("assignment example", 'Type "Hi" on the LED matrix and then send back on MQTT on topic hudson message "I am done"',
     "I am done", "hudson"),
    ("plain wording", "write Hi on the LED matrix and then tell me over MQTT that it is done", "I am done", None),
    ("long text scrolls", 'show "Smart Glasses by Hudson" on the matrix and tell me when it is done', "I am done", None),
    ("custom reply", "display ok on the led matrix and reply with message 'finished!'", "finished!", None),
    ("status", "/status", "Smart Glasses is running", None),
    ("out of domain", "make me a sandwich and tell me when it's done", "Sorry, I can't do that", None),
    ("no reply asked", 'type "bye" on the matrix', None, None),
]


# Stage 4: the LLM plans every command (about 11 s each), the IMU, the safety filter, the phone audio fallback.
# "re:" = the reply must match this regular expression.
STAGE4 = [
    ("assignment example", 'Type "Hi" on the LED matrix and then send back on MQTT on topic hudson message "I am done"',
     "I am done", "hudson"),
    ("plain wording", "write Hi on the LED matrix and then tell me over MQTT that it is done", "I am done", None),
    ("icon + done", "put a heart on the matrix and tell me when it's done", "I am done", None),
    ("yaw", "what is the yaw? tell me over MQTT", r"re:-?\d+ ?(deg|°)|^-?\d+$|: -?\d+", None),
    ("pitch", "Send me the current pitch", r"re:-?\d+ ?(deg|°)|^-?\d+$|: -?\d+", None),
    ("motion", "Am I moving or still? reply over mqtt", r"re:(?i)still|moving", None),
    ("yaw on matrix + reply", "Get the yaw, write it on the matrix and then send it to me", r"re:-?\d+ ?(deg|°)|^-?\d+$|: -?\d+", None),
    ("say, no phone page", 'say "hello there" and then tell me you are done', "I am done", None),
    ("status", "/status", "Smart Glasses is running", None),
    ("safety filter", "who is the person in front of me?", "Sorry, I can't do that", None),
    ("LLM refuses", "what is 2 + 2?", "Sorry", None),
    ("identify (camera)", "what is in front of me? tell me over MQTT", "re:It looks like|can't identify|not sure", None),
]
STAGES = {"1": STAGE1, "4": STAGE4}


def matches(expect, text):
    if expect.startswith("re:"):
        return re.search(expect[3:], text) is not None
    return expect.lower() in text.lower()


class Tester:
    def __init__(self):
        self.q = queue.Queue()
        self.status = None
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets", protocol=mqtt.MQTTv5)
        self.c.on_message = self.on_message
        self.c.connect(BROKER, PORT, keepalive=30)
        self.c.loop_start()
        self.extra = set()
        time.sleep(1.0)
        self.c.subscribe(CMD, options=SubscribeOptions(qos=1, noLocal=True))   # only other clients' messages
        self.c.subscribe(STATUS, qos=1)
        time.sleep(1.0)

    def watch(self, topic):
        if topic not in self.extra:
            self.extra.add(topic)
            self.c.subscribe(topic, options=SubscribeOptions(qos=1, noLocal=True))
            time.sleep(0.5)

    def on_message(self, c, u, msg):
        text = msg.payload.decode("utf-8", errors="replace")
        if msg.topic == STATUS:
            try:
                self.status = json.loads(text)
            except ValueError:
                pass
            return
        self.q.put((time.time(), msg.topic, text))

    def drain(self):
        while not self.q.empty():
            self.q.get_nowait()

    def done_count(self):
        return (self.status or {}).get("commands_done", -1)

    def run_case(self, name, command, expect, extra_topic, timeout=120.0):
        """Send one command and collect EVERYTHING the board says until it has finished that command
        (its status counter goes up and it is idle again), so replies can't leak into the next case.
        A "Sorry ..." reply never counts as an answer unless a refusal is what's expected."""
        if extra_topic:
            self.watch(extra_topic)
        self.drain()
        before = self.done_count()
        t0 = time.time()
        self.c.publish(CMD, command, qos=1)
        got, finished = [], False
        while time.time() < t0 + timeout:
            try:
                t, topic, text = self.q.get(timeout=0.2)
                got.append({"topic": topic, "text": text, "after_s": round(t - t0, 2)})
            except queue.Empty:
                pass
            s = self.status or {}
            if s.get("commands_done", -1) > before and s.get("state") == "idle":
                finished = True
                time.sleep(1.0)                          # late replies on the extra topic
                while not self.q.empty():
                    t, topic, text = self.q.get_nowait()
                    got.append({"topic": topic, "text": text, "after_s": round(t - t0, 2)})
                break
        wants_refusal = expect is not None and expect.startswith("Sorry")
        def good(m):
            if m["text"].startswith("Sorry") and not wants_refusal:
                return False
            return matches(expect, m["text"])
        on_cmd = [m for m in got if m["topic"] == CMD and expect is not None and good(m)]
        on_extra = [m for m in got if extra_topic and m["topic"] == extra_topic and good(m)]
        if expect is None:
            ok = finished and not [m for m in got if m["topic"] == CMD]
        else:
            ok = finished and bool(on_cmd) and (not extra_topic or bool(on_extra))
        return {"name": name, "command": command, "ok": ok, "finished": finished,
                "reply_s": on_cmd[0]["after_s"] if on_cmd else None, "messages": got}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--stage", choices=list(STAGES), default="4")
    args = ap.parse_args()
    t = Tester()
    print("status message:", json.dumps(t.status)[:300] if t.status else "NONE (is the app running?)")
    rows = []
    for r in range(args.repeat):
        for name, cmd, expect, extra in STAGES[args.stage]:
            res = t.run_case(name, cmd, expect, extra)
            res["round"] = r + 1
            rows.append(res)
            reply = next((m["text"] for m in res["messages"] if m["topic"] == CMD), "(no reply)")
            print(f"{'PASS' if res['ok'] else 'FAIL'}  {name:<20} {str(res['reply_s']) + ' s':>8}  {reply[:90]}")
            time.sleep(0.5)
    passed = sum(r["ok"] for r in rows)
    times = [r["reply_s"] for r in rows if r["reply_s"]]
    print(f"\n{passed}/{len(rows)} passed" + (f"; reply time median {sorted(times)[len(times) // 2]} s, "
                                               f"max {max(times)} s" if times else ""))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"mqtt_suite_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"stage": "stage" + args.stage, "status": t.status, "rows": rows}, indent=1), encoding="utf-8")
    print("saved", out.name)
    t.c.loop_stop()


if __name__ == "__main__":
    main()
