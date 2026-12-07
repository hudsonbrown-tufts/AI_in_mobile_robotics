"""The MQTT connection to the class broker (ws://test.mosquitto.org:8080).

- Commands arrive on CMD_TOPIC (ME193/q/hudson/cmd); each one is handed to
  on_command(text).
- Replies go on the same topic (Hudson's choice), so the board must not treat
  its own replies as commands:
    1. MQTT v5 "no local" subscription: the broker doesn't send our own messages back;
    2. backup: anything we published in the last ECHO_S seconds is ignored if it comes back.
- Status: a retained JSON heartbeat on STATUS_TOPIC every HEARTBEAT_S, and a
  retained "offline" last-will, so anyone can see if it's running.
- Reconnects by itself (also after the WiFi changes or DNS was down at start).
"""

import json
import random
import socket
import struct
import threading
import time
import uuid
from collections import deque

import paho.mqtt.client as mqtt
from paho.mqtt.subscribeoptions import SubscribeOptions

ECHO_S = 30.0
PUBLIC_DNS = ["1.1.1.1", "8.8.8.8", "9.9.9.9"]


def dns_query(host, server, timeout=3.0):
    """Ask one DNS server for host's IPv4 address (a minimal A-record query over UDP; no extra packages)."""
    qid = random.randint(0, 0xFFFF)
    qname = b"".join(bytes([len(p)]) + p.encode() for p in host.split(".")) + b"\0"
    packet = struct.pack(">HHHHHH", qid, 0x0100, 1, 0, 0, 0) + qname + struct.pack(">HH", 1, 1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        s.sendto(packet, (server, 53))
        data, _ = s.recvfrom(2048)
    rid, flags, qd, an = struct.unpack(">HHHH", data[:8])
    if rid != qid or flags & 0x000F or an == 0:
        raise OSError(f"no answer for {host} from {server}")
    pos = 12 + len(qname) + 4                      # skip the header and our question
    for _ in range(an):
        if data[pos] & 0xC0 == 0xC0:               # name as a pointer
            pos += 2
        else:                                      # name as labels
            while data[pos]:
                pos += data[pos] + 1
            pos += 1
        rtype, _, _, rdlen = struct.unpack(">HHIH", data[pos:pos + 10])
        pos += 10
        if rtype == 1 and rdlen == 4:
            return socket.inet_ntoa(data[pos:pos + 4])
        pos += rdlen
    raise OSError(f"no IPv4 address for {host} from {server}")


def resolve(host, log=print):
    """host -> IPv4 address. The normal lookup first; if the container's DNS is stale (it keeps the DNS
    servers of the network it was created on, e.g. Tufts servers that a phone hotspot can't reach), ask
    public DNS servers directly."""
    try:
        return socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
    except socket.gaierror as exc:
        for server in PUBLIC_DNS:
            try:
                ip = dns_query(host, server)
                log(f"MQTT: the normal DNS lookup failed ({exc}); {server} says {host} is {ip}")
                return ip
            except OSError:
                continue
        raise


class MqttLink:
    def __init__(self, host, port, cmd_topic, status_topic, on_command, log=print, transport="websockets"):
        self.host, self.port = host, port
        self.cmd_topic, self.status_topic = cmd_topic, status_topic
        self.on_command = on_command
        self.log = log
        self.connected = False
        self.sent = deque(maxlen=50)          # (time, topic, payload) for the echo check
        self.lock = threading.Lock()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport=transport,
                                  client_id=f"smart-glasses-{uuid.uuid4().hex[:8]}",
                                  protocol=mqtt.MQTTv5)
        self.client.will_set(status_topic, json.dumps({"app": "smart-glasses", "state": "offline"}),
                             qos=1, retain=True)
        self.client.reconnect_delay_set(1, 30)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        threading.Thread(target=self._connect_loop, daemon=True).start()

    # ---------------------------------------------------------------- connection
    def _connect_loop(self):
        """First connect (retries until DNS / WiFi work); after that paho reconnects by itself."""
        while True:
            try:
                ip = resolve(self.host, self.log)
                self.client.connect(ip, self.port, keepalive=30)
                self.client.loop_start()
                self.last_ok = time.time()
                threading.Thread(target=self._watchdog, daemon=True).start()
                return
            except Exception as exc:
                self.log(f"MQTT: can't reach {self.host}:{self.port} yet ({exc}); retrying in 5 s")
                time.sleep(5)

    def _watchdog(self):
        """paho reconnects to the address it already has. After a network change (Tufts <-> phone hotspot)
        that address or the container's DNS can be stale, so if we've been down for 30 s, look the broker
        up again (with the public-DNS fallback) and reconnect to the fresh address."""
        while True:
            time.sleep(10)
            if self.connected:
                self.last_ok = time.time()
                continue
            if time.time() - self.last_ok < 30:
                continue
            try:
                ip = resolve(self.host, self.log)
                self.client.host = ip
                self.client.reconnect()
                self.log(f"MQTT: watchdog reconnecting to {self.host} at {ip}")
            except Exception as exc:
                self.log(f"MQTT: watchdog couldn't reconnect ({exc})")
            self.last_ok = time.time()          # wait another 30 s before the next try

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            self.log(f"MQTT: connect refused: {reason_code}")
            return
        self.connected = True
        client.subscribe(self.cmd_topic, options=SubscribeOptions(qos=1, noLocal=True))
        self.log(f"MQTT: connected to {self.host}:{self.port}, listening on {self.cmd_topic}")

    def _on_disconnect(self, client, userdata, flags, reason_code, properties):
        self.connected = False
        self.log(f"MQTT: disconnected ({reason_code}); reconnecting")

    def _on_message(self, client, userdata, msg):
        text = msg.payload.decode("utf-8", errors="replace").strip()
        now = time.time()
        with self.lock:
            if any(topic == msg.topic and payload == text and now - t < ECHO_S for t, topic, payload in self.sent):
                return                      # our own reply coming back
        self.on_command(text)

    # ---------------------------------------------------------------- sending
    def publish(self, topic, text, retain=False):
        with self.lock:
            self.sent.append((time.time(), topic, text))
        info = self.client.publish(topic, text, qos=1, retain=retain)
        return info.rc == mqtt.MQTT_ERR_SUCCESS

    def publish_status(self, status):
        self.client.publish(self.status_topic, json.dumps(status), qos=0, retain=True)
