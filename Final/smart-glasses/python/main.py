"""Smart Glasses (ME193 final project), the Linux side.  STAGE 4: the LLM drives the skills.

A command (MQTT: ws://test.mosquitto.org:8080, topic ME193/q/hudson/cmd) goes:
    safety filter -> LLM (Qwen2.5-1.5B on this board, grammar-constrained JSON)
    -> plan checker -> skills, one at a time (skills.py)
and answers on MQTT when asked. Spoken answers go to the phone's Listen page
(web.py, http://<board>:7000). If the LLM is offline, the Stage 1 fixed parser
still handles "type X on the matrix" and /status.
Status: retained JSON on ME193/q/hudson/status every few seconds (also pushed to
the web page), and "/status" as a command. Every command is logged to
command_log.jsonl (for the write-up's reliability numbers).
"""

import itertools
import json
import queue
import threading
import time
from pathlib import Path

from arduino.app_utils import App, Bridge

import fixed_commands
from camera import Camera
from identify import Identifier
from imu_stream import ImuStream
from mqtt_link import MqttLink
from nod_control import NodControl
from photos import PhotoStore
from planner import Interrupted as PlannerInterrupted
from planner import Planner
from settings import Settings
from skills import Interrupted as SkillsInterrupted
from skills import SkillError, Skills
from voice import Voice
from web import Web

VERSION = "stage5.1"
BROKER, PORT = "test.mosquitto.org", 8080
CMD_TOPIC = "ME193/q/hudson/cmd"
STATUS_TOPIC = "ME193/q/hudson/status"
HEARTBEAT_S = 5.0
MAX_QUEUE = 10
LOG_PATH = Path(__file__).resolve().parent / "command_log.jsonl"

# MQTT is the most important input: it goes first, it interrupts voice / nod work, and while an MQTT
# command is waiting or running no new voice question or nod starts (Hudson, 2026-12-08).
commands = queue.PriorityQueue()                 # (priority, order, time, text, source)
PRIORITY = {"mqtt": 0, "voice": 1, "nod": 2}
order = itertools.count()
interrupt = threading.Event()                    # set by an incoming MQTT command while voice / nod work runs
mqtt_pending = [0]                               # MQTT commands queued or running
state = {"app": "smart-glasses", "version": VERSION, "state": "starting", "doing": "starting up",
         "started": time.time(), "commands_done": 0, "last_command": None, "last_result": None,
         "matrix": "unknown", "imu": "unknown", "mqtt": "connecting", "llm": "starting",
         "audio": "no Listen page connected", "camera": "closed", "last_seen": None, "nod": "no model yet",
         "voice": "starting",
         "errors": []}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def on_command(text):
    """Called from the MQTT thread: queue it; the main loop runs it."""
    if commands.qsize() >= MAX_QUEUE:
        link.publish(CMD_TOPIC, "Sorry, I'm busy: too many commands waiting. Try again in a moment.")
        return
    mqtt_pending[0] += 1
    put(text, "mqtt")
    if state.get("source") in ("voice", "nod") and state["state"] == "busy":
        interrupt.set()                          # MQTT overrides whatever voice / nod work is running


def put(text, source):
    commands.put((PRIORITY[source], next(order), time.time(), text, source))


def status_text():
    up = time.time() - state["started"]
    last = state["last_command"]
    return (f"Smart Glasses is running ({VERSION}, up {up / 60:.0f} min). Doing now: {state['doing']}. "
            f"Commands done: {state['commands_done']}"
            + (f"; last: {last!r} -> {state['last_result']}" if last else "")
            + f". LLM: {state['llm']}. Matrix: {state['matrix']}. IMU: {state['imu']}. Audio: {state['audio']}."
            + f" Waiting: {commands.qsize()}.")


link = MqttLink(BROKER, PORT, CMD_TOPIC, STATUS_TOPIC, on_command, log=log)
planner = Planner(log=log)
web = Web(log=log)
camera = Camera(log=log)
photos = PhotoStore(camera, log=log)
web.add_photo_api(camera, photos)
identifier = Identifier(log=log)
skills = Skills(link, CMD_TOPIC, web, state, status_text, camera=camera, identifier=identifier, log=log)
stream = ImuStream(log=log)                      # Stage 5: 50 Hz head motion from the sketch
nod = NodControl(stream, log=log)                # the trained nod detector (data/gestures/model.json)
web.add_nod_api(stream, nod)
NOD_COMMAND = "__nod__"                          # queued when a nod is detected: identify -> say, no LLM
NOD_PLAN = [{"skill": "identify"}, {"skill": "say", "text": "It looks like {object}"}]
settings = Settings()                            # Stage 5.1: wake word etc. (data/settings.json, set on the website)
voice_events = queue.Queue()
voice = Voice(settings, voice_events, log=log)   # webcam mic -> wake word -> the question (Vosk, offline)
web.add_settings_api(settings, voice)
NOT_CAUGHT = "__not_caught__"                    # a wake word, but the question wasn't understood


def for_voice(plan):
    """A spoken question gets spoken answers: reply -> say, and "can't do" / status are said too."""
    out = []
    for s in plan:
        k = s.get("skill")
        if k == "reply":
            out.append({"skill": "say", "text": s["text"]})
        elif k == "cannot_do":
            out.append({"skill": "say", "text": "Sorry, I can't do that. " + s.get("reason", "")})
        elif k == "status":
            out.append({"skill": "say", "text": f"I'm running. Language model {state['llm'].split(' (')[0]}; "
                                                f"head nod {state['nod'].split(',')[0]}."})
        else:
            out.append(s)
    return out


# ------------------------------------------------------------------ main loop --
last_heartbeat = 0.0
last_check = 0.0


def check_hardware():
    try:
        Bridge.call("ping")
        state["matrix"] = "ok"
        imu = str(Bridge.call("get_imu"))
        parts = imu.split(",")
        state["imu"] = ("ok" if len(parts) > 5 and parts[5] == "1" else "learning gyro offset (hold still)") if imu.startswith("1,") \
            else "not answering (check wires)"
    except Exception:
        state["matrix"] = state["imu"] = "sketch not answering"
    n = web.listening()
    state["audio"] = f"{n} phone(s) listening" if n else "no Listen page connected"
    state["camera"] = (f"open ({camera.name})" if camera.is_open else "closed") +         (f"; {camera.error}" if camera.error else "")
    state["llm"] = planner.state + (f" ({planner.model})" if planner.model else "")
    state["voice"] = voice.state
    ns = nod.status()
    state["nod"] = "no model yet (train it on /nod.html)" if not ns["model"] else \
        f"{ns['model']['chosen']} detector, {'on' if ns['enabled'] else 'off'}, {ns['event_id']} nods since start"


def heartbeat():
    state["mqtt"] = "connected" if link.connected else "connecting"
    state["uptime_s"] = round(time.time() - state["started"])
    state["waiting"] = commands.qsize()
    public = {k: v for k, v in state.items() if k != "started"}
    if link.connected:
        link.publish_status(public)
    try:
        web.status(public)
    except Exception:
        pass


def handle(t_received, text, source="mqtt"):
    t0 = time.time()
    interrupt.clear()
    state["source"] = source
    voice.paused = True                          # don't listen to ourselves while answering
    abort = None if source == "mqtt" else interrupt   # only voice / nod work can be interrupted
    skills.abort = abort
    is_nod = text == NOD_COMMAND
    quick = fixed_commands.STATUS.match(text) is not None          # /status: answered at once, no LLM
    doing = "nod: looking" if is_nod else ("answering /status" if quick else "thinking (LLM)")
    label = {"nod": "(head nod)", "voice": f"(said) {text}"}.get(source, text)
    state.update(state="busy", last_command=label[:200], doing=doing)
    heartbeat()
    if is_nod:                                   # the head nod skips the LLM: fixed, fast plan
        plan, how = [dict(s) for s in NOD_PLAN], "nod (no LLM)"
    elif text == NOT_CAUGHT:
        plan, how = [{"skill": "say", "text": "Sorry, I didn't catch that."}], "voice (not understood)"
    else:
        try:
            plan, how = planner.plan(text, channel="voice" if source == "voice" else "mqtt", abort=abort)
        except PlannerInterrupted:
            plan, how = [], "interrupted by an MQTT command (while planning)"
        if source == "voice":
            plan = for_voice(plan)
    t_plan = time.time() - t0
    log(f"command {text!r} -> [{how}] {plan}")
    try:
        results = skills.run_plan(plan)
        outcome, detail = "done", results
    except SkillsInterrupted:
        outcome, detail = "interrupted", "an MQTT command came in, so this was dropped"
    except SkillError as exc:
        outcome, detail = "failed", str(exc)
        try:
            skills.reply(f"Sorry, that didn't work: {exc}")
        except SkillError:
            pass
    state.update(state="idle", doing="nothing (waiting for a command)",
                 last_result=outcome if outcome == "done" else f"failed: {detail}")
    state["commands_done"] += 1
    if outcome != "done":
        state["errors"] = (state["errors"] + [f"{time.strftime('%H:%M:%S')} {detail}"])[-5:]
    voice.paused = False
    if source == "mqtt":
        mqtt_pending[0] = max(0, mqtt_pending[0] - 1)
    if how.startswith("interrupted"):
        outcome, detail = "interrupted", "an MQTT command came in, so this was dropped"
    skills.abort = None
    state["source"] = None
    entry = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "command": text, "source": source, "how": how, "plan": plan,
             "outcome": outcome, "detail": detail, "wait_s": round(t0 - t_received, 3),
             "plan_s": round(t_plan, 3), "run_s": round(time.time() - t0, 3)}
    log(f"  {outcome} in {entry['run_s']} s (plan {entry['plan_s']} s): {detail}")
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    heartbeat()


def loop():
    global last_heartbeat, last_check
    now = time.time()
    if state["state"] == "starting":
        check_hardware()
        if state["matrix"] == "ok":
            try:
                Bridge.call("show_text", "ready")
            except Exception:
                pass
            state.update(state="idle", doing="nothing (waiting for a command)")
    stream.poll()                                # head motion for the nod detector
    if nod.take():
        try:                                     # the Listen page beeps, so the wearer knows the nod registered
            web.ui.send_message("nod", {"id": nod.event_id, "acting": nod.enabled and state["state"] == "idle"})
        except Exception:
            pass
        if nod.enabled and state["state"] == "idle" and commands.empty() and not mqtt_pending[0]:
            put(NOD_COMMAND, "nod")
    while not voice_events.empty():              # wake word / spoken question (from the voice thread)
        kind, text = voice_events.get_nowait()
        if kind == "wake":
            state["doing"] = "listening for your question"
            try:
                web.ui.send_message("listening", {})
                Bridge.call("show_text", "?")
            except Exception:
                pass
            log("voice: wake word heard")
        elif kind == "question":
            log(f"voice: heard {text!r}")
            web.answer("heard", text or "(not understood)")
            if mqtt_pending[0]:
                log("voice: question dropped (an MQTT command comes first)")
            else:
                put(text if text else NOT_CAUGHT, "voice")
    if now - last_check > 2.0:
        last_check = now
        check_hardware()
    if now - last_heartbeat > HEARTBEAT_S:
        last_heartbeat = now
        heartbeat()
    try:
        _, _, t_received, text, source = commands.get(timeout=0.2)
    except queue.Empty:
        return
    handle(t_received, text, source)


log(f"Smart Glasses {VERSION} starting; commands on {CMD_TOPIC} at {BROKER}:{PORT}; web page on port 7000")
App.run(user_loop=loop)
