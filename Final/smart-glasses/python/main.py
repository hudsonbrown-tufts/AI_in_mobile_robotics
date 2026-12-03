"""Smart Glasses (ME193 final project), the Linux side.  STAGE 1: no model yet.

Commands arrive on MQTT (ws://test.mosquitto.org:8080, topic ME193/q/hudson/cmd).
Each command becomes a PLAN, a list of skill steps (fixed_commands.py now; the
LLM from Stage 2 on), and the steps run one at a time:
    matrix_text  show text on the LED matrix (waits until it has been shown in full)
    reply        answer on MQTT (on the command topic, plus a topic the command names)
    status       answer with what the glasses are doing
    cannot_do    say what can't be done and why (never guess)
Status: retained JSON on ME193/q/hudson/status every few seconds, and "/status"
as a command. Every command is logged to command_log.jsonl (for the write-up's
reliability numbers).
"""

import json
import queue
import re
import time
from pathlib import Path

from arduino.app_utils import App, Bridge

import fixed_commands
from mqtt_link import MqttLink

VERSION = "stage1"
BROKER, PORT = "test.mosquitto.org", 8080
CMD_TOPIC = "ME193/q/hudson/cmd"
STATUS_TOPIC = "ME193/q/hudson/status"
HEARTBEAT_S = 5.0
MAX_QUEUE = 10
MAX_MATRIX_TEXT = 100            # the Bridge refuses messages over ~128 bytes
LOG_PATH = Path(__file__).resolve().parent / "command_log.jsonl"
SAFE_TOPIC = re.compile(r"^[A-Za-z0-9_\-]+(/[A-Za-z0-9_\-]+)*$")

commands = queue.Queue()
state = {"app": "smart-glasses", "version": VERSION, "state": "starting", "doing": "starting up",
         "started": time.time(), "commands_done": 0, "last_command": None, "last_result": None,
         "matrix": "unknown", "mqtt": "connecting", "errors": []}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def on_command(text):
    """Called from the MQTT thread: queue it; the main loop runs it."""
    if commands.qsize() >= MAX_QUEUE:
        link.publish(CMD_TOPIC, "Sorry, I'm busy: too many commands waiting. Try again in a moment.")
        return
    commands.put((time.time(), text))


link = MqttLink(BROKER, PORT, CMD_TOPIC, STATUS_TOPIC, on_command, log=log)


# ------------------------------------------------------------------ skills ---
class SkillError(Exception):
    pass


def matrix_text(text):
    clean = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))[:MAX_MATRIX_TEXT]
    try:
        scrolls = int(Bridge.call("show_text", clean))
    except Exception as exc:
        raise SkillError(f"the LED matrix isn't answering ({exc})")
    # wait until the person could read it: one full pass of the scroll (or 1.5 s if it fits)
    limit = time.time() + (len(clean) * 6 + 20) * 0.07 + 4.0
    while time.time() < limit:
        try:
            if int(Bridge.call("text_passes")) >= 1:
                return f"showed {clean!r}" + (" (scrolling)" if scrolls else "")
        except Exception:
            pass
        time.sleep(0.1)
    raise SkillError("the text was sent to the matrix, but it never reported being shown")


def reply(text, topic=None):
    text = str(text)[:500]
    ok = link.publish(CMD_TOPIC, text)
    if topic and topic != CMD_TOPIC:
        if not SAFE_TOPIC.match(topic) or len(topic) > 64:
            raise SkillError(f"I won't publish on the topic {topic!r} (not a plain topic name)")
        ok = link.publish(topic, text) and ok
    if not ok:
        raise SkillError("MQTT isn't connected, so the reply couldn't be sent")
    return f"replied {text!r}" + (f" (also on {topic})" if topic else "")


def status_text():
    up = time.time() - state["started"]
    last = state["last_command"]
    return (f"Smart Glasses is running ({VERSION}, up {up / 60:.0f} min). Doing now: {state['doing']}. "
            f"Commands done: {state['commands_done']}"
            + (f"; last: {last!r} -> {state['last_result']}" if last else "")
            + f". Matrix: {state['matrix']}. Waiting: {commands.qsize()}.")


def run_plan(plan):
    results = []
    for step in plan:
        skill = step.get("skill")
        if skill == "matrix_text":
            state["doing"] = f"showing {step['text']!r} on the LED matrix"
            results.append(matrix_text(step["text"]))
        elif skill == "reply":
            state["doing"] = "sending the reply"
            results.append(reply(step.get("text", "I am done"), step.get("topic")))
        elif skill == "status":
            results.append(reply(status_text()))
        elif skill == "cannot_do":
            results.append(reply("Sorry, I can't do that. " + step.get("reason", "")))
        else:
            raise SkillError(f"unknown skill {skill!r}")
    return results


# ------------------------------------------------------------------ main loop --
last_heartbeat = 0.0
last_ping = 0.0


def heartbeat():
    state["mqtt"] = "connected" if link.connected else "connecting"
    state["uptime_s"] = round(time.time() - state["started"])
    state["waiting"] = commands.qsize()
    if link.connected:
        link.publish_status({k: v for k, v in state.items() if k != "started"})


def check_sketch():
    try:
        Bridge.call("ping")
        state["matrix"] = "ok"
    except Exception:
        state["matrix"] = "sketch not answering"


def handle(t_received, text):
    t0 = time.time()
    plan = fixed_commands.parse(text)
    state.update(state="busy", last_command=text[:200])
    log(f"command {text!r} -> plan {plan}")
    try:
        results = run_plan(plan)
        outcome, detail = "done", results
    except SkillError as exc:
        outcome, detail = "failed", str(exc)
        try:
            reply(f"Sorry, that didn't work: {exc}")
        except SkillError:
            pass
    state.update(state="idle", doing="nothing (waiting for a command)",
                 last_result=outcome if outcome == "done" else f"failed: {detail}")
    state["commands_done"] += 1
    if outcome != "done":
        state["errors"] = (state["errors"] + [f"{time.strftime('%H:%M:%S')} {detail}"])[-5:]
    entry = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "command": text, "plan": plan, "outcome": outcome,
             "detail": detail, "wait_s": round(t0 - t_received, 3), "run_s": round(time.time() - t0, 3)}
    log(f"  {outcome} in {entry['run_s']} s: {detail}")
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    heartbeat()


def loop():
    global last_heartbeat, last_ping
    now = time.time()
    if state["state"] == "starting":
        check_sketch()
        if state["matrix"] == "ok":
            matrix_text_safe("ready")
            state.update(state="idle", doing="nothing (waiting for a command)")
    if now - last_ping > 2.0:
        last_ping = now
        check_sketch()
    if now - last_heartbeat > HEARTBEAT_S:
        last_heartbeat = now
        heartbeat()
    try:
        t_received, text = commands.get(timeout=0.2)
    except queue.Empty:
        return
    handle(t_received, text)


def matrix_text_safe(text):
    try:
        Bridge.call("show_text", text)
    except Exception:
        pass


log(f"Smart Glasses {VERSION} starting; commands on {CMD_TOPIC} at {BROKER}:{PORT}")
App.run(user_loop=loop)
