"""A very simple window for testing the glasses over MQTT (runs on the laptop).

Type a command and press Enter (or Send). The board's replies show in the log, and the
line at the top shows its live status (what it's doing, LLM, IMU, audio, what it last saw).

    .venv/Scripts/python Final/testing/mqtt_gui.py
"""
import json
import queue
import time
import tkinter as tk
from tkinter import ttk

import paho.mqtt.client as mqtt
from paho.mqtt.subscribeoptions import SubscribeOptions

BROKER, PORT = "test.mosquitto.org", 8080
CMD, STATUS = "ME193/q/hudson/cmd", "ME193/q/hudson/status"
QUICK = [
    "/status",
    "look at the object in front of me and say what it is out loud",
    "what is in front of me? tell me over MQTT",
    'say "hello" and tell me when done',
    "what is the yaw? tell me over MQTT",
    'Type "Hi" on the LED matrix and then send back on MQTT message "I am done"',
]

inbox = queue.Queue()


def on_connect(client, userdata, flags, rc, props):
    client.subscribe(CMD, options=SubscribeOptions(qos=1, noLocal=True))   # only what others (the board) send
    client.subscribe(STATUS)
    inbox.put(("info", "connected to the broker"))


def on_message(client, userdata, msg):
    text = msg.payload.decode("utf-8", errors="replace")
    inbox.put(("status", text) if msg.topic == STATUS else ("reply", text))


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets", protocol=mqtt.MQTTv5)
client.on_connect = on_connect
client.on_message = on_message
client.connect_async(BROKER, PORT, keepalive=30)
client.loop_start()

root = tk.Tk()
root.title("Smart Glasses: MQTT test")
root.geometry("760x520")

status_var = tk.StringVar(value="connecting…")
ttk.Label(root, textvariable=status_var, wraplength=740, foreground="#335").pack(fill="x", padx=10, pady=(10, 4))

row = ttk.Frame(root)
row.pack(fill="x", padx=10)
entry = ttk.Entry(row, font=("Segoe UI", 11))
entry.pack(side="left", fill="x", expand=True)
sent_at = {"t": None}


def send(text=None):
    text = (text if text is not None else entry.get()).strip()
    if not text:
        return
    client.publish(CMD, text, qos=1)
    sent_at["t"] = time.time()
    add(f"> {text}", "sent")
    entry.delete(0, "end")


ttk.Button(row, text="Send", command=send).pack(side="left", padx=(6, 0))
entry.bind("<Return>", lambda e: send())

quick = ttk.Frame(root)
quick.pack(fill="x", padx=10, pady=6)
for q in QUICK:
    ttk.Button(quick, text=q if len(q) < 40 else q[:38] + "…", command=lambda q=q: send(q)).pack(anchor="w", pady=1)

log = tk.Text(root, font=("Consolas", 10), wrap="word", height=14)
log.pack(fill="both", expand=True, padx=10, pady=(0, 10))
log.tag_config("sent", foreground="#1f6feb")
log.tag_config("reply", foreground="#1a7f37")
log.tag_config("info", foreground="#888")


def add(line, tag):
    log.insert("end", f"{time.strftime('%H:%M:%S')}  {line}\n", tag)
    log.see("end")


def poll():
    while not inbox.empty():
        kind, text = inbox.get()
        if kind == "status":
            try:
                s = json.loads(text)
            except ValueError:
                continue
            seen = s.get("last_seen") or {}
            status_var.set(f"{s.get('state', '?')}: {s.get('doing', '')}  |  LLM: {s.get('llm', '?')}  |  "
                           f"IMU: {s.get('imu', '?')}  |  audio: {s.get('audio', '?')}  |  "
                           f"last seen: {seen.get('phrase', '-')}")
        elif kind == "reply":
            after = f" ({time.time() - sent_at['t']:.1f} s)" if sent_at["t"] else ""
            add(f"< {text}{after}", "reply")
        else:
            add(text, "info")
    root.after(200, poll)


poll()
entry.focus()
root.mainloop()
client.loop_stop()
