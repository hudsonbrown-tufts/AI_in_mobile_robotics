"""Test the phone's Listen page protocol WITHOUT a phone (run on the laptop, Smart Glasses app running).

Connects to the board's web page (Socket.IO on port 7000) exactly like assets/app.js does:
"listen_ping" {unlocked: true} every 3 s, and on each "say" it waits a moment (as if
speaking) and answers "spoken" {id}. Then it sends a command over MQTT that uses the
say skill, and checks that (1) the page got the sentence, (2) the board waited for
"spoken" before going on, and (3) the status says a phone is listening.

    .venv/Scripts/python -m pip install "python-socketio[client]"
    .venv/Scripts/python Final/testing/fake_listen_page.py
"""

import json
import threading
import time

import paho.mqtt.client as mqtt
import socketio
from paho.mqtt.subscribeoptions import SubscribeOptions

BOARD = "http://10.247.137.108:7000"
CMD, STATUS = "ME193/q/hudson/cmd", "ME193/q/hudson/status"
SPEAK_S = 1.5

said, answers, replies, status = [], [], [], {}
sio = socketio.Client()


@sio.on("say")
def on_say(msg):
    said.append((time.time(), msg))
    def done():
        time.sleep(SPEAK_S)                       # "speaking"
        sio.emit("spoken", {"id": msg["id"]})
    threading.Thread(target=done, daemon=True).start()


@sio.on("answer")
def on_answer(msg):
    answers.append(msg)


def pinger():
    while sio.connected:
        sio.emit("listen_ping", {"unlocked": True})
        time.sleep(3)


sio.connect(BOARD, transports=["websocket", "polling"])
threading.Thread(target=pinger, daemon=True).start()

m = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets", protocol=mqtt.MQTTv5)
def on_msg(c, u, msg):
    if msg.topic == STATUS:
        status.update(json.loads(msg.payload))
    else:
        replies.append((time.time(), msg.payload.decode()))
m.on_message = on_msg
m.connect("test.mosquitto.org", 8080)
m.loop_start()
m.subscribe(CMD, options=SubscribeOptions(qos=1, noLocal=True))
m.subscribe(STATUS)
time.sleep(8)                                     # a few pings, so the board counts this page
print("board audio status:", status.get("audio"))

t0 = time.time()
m.publish(CMD, 'say "hello from the glasses" and then tell me you are done', qos=1)
while time.time() - t0 < 90 and not replies:
    time.sleep(0.2)
ok_said = bool(said) and "hello from the glasses" in said[0][1]["text"].lower()
ok_reply = bool(replies) and "done" in replies[0][1].lower()
order_ok = ok_said and ok_reply and replies[0][0] - said[0][0] >= SPEAK_S - 0.2
print(f"page got 'say': {ok_said} {said[0][1] if said else ''}")
print(f"MQTT reply: {replies[0][1] if replies else None!r}")
print(f"reply came {replies[0][0] - said[0][0]:.1f} s after the page got the sentence (speaking takes {SPEAK_S} s): "
      f"{'waited for spoken' if order_ok else 'DID NOT WAIT'}" if ok_said and ok_reply else "")
print(f"history lines on the page: {[a['kind'] + ': ' + a['text'] for a in answers]}")
print("PASS" if (ok_said and ok_reply and order_ok and "1 phone" in str(status.get('audio'))) else "FAIL")
sio.disconnect()
m.loop_stop()
