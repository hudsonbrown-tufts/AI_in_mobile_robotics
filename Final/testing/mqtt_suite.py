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

    def run_case(self, name, command, expect, extra_topic, timeout=25.0):
        if extra_topic:
            self.watch(extra_topic)
        self.drain()
        t0 = time.time()
        self.c.publish(CMD, command, qos=1)
        got, seen_extra, first_t = [], False, None
        wait_until = t0 + (timeout if expect else 6.0)
        while time.time() < wait_until:
            try:
                t, topic, text = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            got.append({"topic": topic, "text": text, "after_s": round(t - t0, 2)})
            if expect and expect.lower() in text.lower():
                if topic == CMD and first_t is None:
                    first_t = t - t0
                if topic == extra_topic:
                    seen_extra = True
                if first_t is not None and (not extra_topic or seen_extra):
                    break
        if expect is None:
            ok = not got
        else:
            ok = first_t is not None and (not extra_topic or seen_extra)
        return {"name": name, "command": command, "ok": ok, "reply_s": round(first_t, 2) if first_t else None,
                "messages": got}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    t = Tester()
    print("status message:", json.dumps(t.status)[:300] if t.status else "NONE (is the app running?)")
    rows = []
    for r in range(args.repeat):
        for name, cmd, expect, extra in STAGE1:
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
    out.write_text(json.dumps({"stage": "stage1", "status": t.status, "rows": rows}, indent=1), encoding="utf-8")
    print("saved", out.name)
    t.c.loop_stop()


if __name__ == "__main__":
    main()
