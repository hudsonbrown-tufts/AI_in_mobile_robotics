"""Stage 0 check, run ON THE BOARD (inside any container that has paho-mqtt, e.g. route-guide).

1. The class broker: ws://test.mosquitto.org:8080 over websockets. Publish a test
   message on ME193/q/hudson/test and check it comes back (round trip time).
2. The IMU: the HW8 stair step tracker app (already running) publishes the
   MPU-6050 rows to the board's own broker; read a few seconds of them.

    docker exec route-guide python /tmp/check_mqtt_imu.py
"""

import json
import time

import paho.mqtt.client as mqtt

RESULT = {}


def class_broker():
    got = {}
    topic = "ME193/q/hudson/test"
    token = f"stage0-{time.time():.3f}"

    def on_message(c, u, msg):
        if msg.payload.decode(errors="replace") == token:
            got["t"] = time.time()

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
    c.on_message = on_message
    t0 = time.time()
    try:
        c.connect("test.mosquitto.org", 8080, keepalive=30)
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}
    c.loop_start()
    time.sleep(1.0)
    c.subscribe(topic)
    time.sleep(1.0)
    t_pub = time.time()
    c.publish(topic, token)
    deadline = time.time() + 10
    while "t" not in got and time.time() < deadline:
        time.sleep(0.05)
    c.loop_stop()
    c.disconnect()
    if "t" not in got:
        return {"ok": False, "error": "connected, but the test message never came back"}
    return {"ok": True, "connect_s": round(t_pub - t0 - 2.0, 2), "round_trip_ms": round(1000 * (got["t"] - t_pub))}


def imu(seconds=4.0):
    rows, errors = [], []

    def on_message(c, u, msg):
        try:
            d = json.loads(msg.payload)
        except ValueError:
            errors.append(msg.payload[:80])
            return
        rows.extend(d.get("rows", []))

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_message = on_message
    try:
        c.connect("127.0.0.1", 1883)
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}
    c.subscribe("ME193/hudson/hw8/steps/raw")
    c.loop_start()
    time.sleep(seconds)
    c.loop_stop()
    c.disconnect()
    if not rows:
        return {"ok": False, "error": "no IMU rows from the step tracker app", "bad_messages": len(errors)}
    first = rows[-1]
    return {"ok": True, "rows_per_s": round(len(rows) / seconds, 1),
            "last_row_accel_g": [round(v, 2) for v in first[:3]],
            "last_row_gyro_dps": [round(v, 1) for v in first[3:6]]}


if __name__ == "__main__":
    RESULT["class_broker_websockets"] = class_broker()
    RESULT["imu_via_step_tracker"] = imu()
    print(json.dumps(RESULT, indent=1))
