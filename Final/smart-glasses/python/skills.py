"""The skills a plan can use (Stage 4). Names and arguments: skills_spec.SKILLS.

run_plan(plan) runs the steps in order. Values found by a step ({yaw}, {pitch},
{roll}, {motion}, {object}) are filled into later steps' text. A step that
can't be done raises SkillError; the caller answers "Sorry, ..." with the reason.
"""

import re
import time

from arduino.app_utils import Bridge

import skills_spec

MAX_MATRIX_TEXT = 100            # the Bridge refuses messages over ~128 bytes
SAFE_TOPIC = re.compile(r"^[A-Za-z0-9_\-]+(/[A-Za-z0-9_\-]+)*$")
ICON_NAMES = skills_spec.ICONS   # same order as ICONS[] in the sketch
LED_MODES = {"off": 0, "on": 1, "blink": 2, "no_audio": 3}


class SkillError(Exception):
    pass


class Skills:
    def __init__(self, link, cmd_topic, web, state, status_text, camera=None, identifier=None, log=print):
        self.link, self.cmd_topic, self.web, self.state = link, cmd_topic, web, state
        self.camera, self.identifier = camera, identifier
        self.status_text = status_text
        self.log = log

    # ------------------------------------------------------------ helpers
    def _call(self, name, *args):
        try:
            return Bridge.call(name, *args)
        except Exception as exc:
            raise SkillError(f"the glasses' microcontroller isn't answering ({name}: {exc})")

    def _wait_shown(self, chars):
        limit = time.time() + (chars * 6 + 20) * 0.07 + 4.0
        while time.time() < limit:
            try:
                if int(Bridge.call("text_passes")) >= 1:
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise SkillError("the matrix never reported showing it")

    @staticmethod
    def fill(text, values):
        # {object} already has its own article ("a mug", "scissors", "something I can't identify"),
        # so drop one the LLM put in front of it: "It looks like a {object}" -> "It looks like {object}"
        text = re.sub(r"(?<![A-Za-z])(a|an|the)\s+\{object\}", "{object}", str(text), flags=re.IGNORECASE)
        return skills_spec.PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), m.group(0))), text)

    # ------------------------------------------------------------ skills
    def matrix_text(self, text):
        clean = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))[:MAX_MATRIX_TEXT]
        scrolls = int(self._call("show_text", clean))
        self._wait_shown(len(clean))
        return f"showed {clean!r}" + (" (scrolling)" if scrolls else "")

    def matrix_icon(self, icon):
        if icon not in ICON_NAMES:
            raise SkillError(f"no icon called {icon!r}")
        self._call("show_icon", ICON_NAMES.index(icon))
        self._wait_shown(0)
        return f"showed the {icon} icon"

    def led(self, mode):
        """The 5 mm LED. main.py's apply_led() decides what it actually shows: while the camera is open
        it is always on (privacy rule), then the "no audio" warning, then this setting."""
        self.state["led_user"] = mode
        self.state["no_audio_led"] = False
        return f"LED {mode}"

    def say(self, text):
        """Spoken on the phone AND written on the matrix, at the same time; done when both are."""
        clean = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))[:MAX_MATRIX_TEXT]
        self._call("show_text", clean)                 # starts on the matrix (doesn't wait)
        self.web.answer("said", text)
        spoken = self.web.say(text)                    # waits until the phone has said it
        self._wait_shown(len(clean))                   # and until the matrix has shown it in full
        if spoken:
            return f"said {text!r} on the phone and showed it on the matrix"
        # nobody listening: it is on the matrix only; blink the "no audio" pattern and say so
        self.state["audio"] = "no Listen page connected"
        self.state["no_audio_led"] = True              # main.py blinks the "no audio" pattern until a phone listens
        return f"no phone listening: showed {text!r} on the matrix only"

    def imu(self, what):
        raw = str(self._call("get_imu"))
        parts = raw.split(",")
        if parts[0] != "1" or len(parts) < 6:
            raise SkillError("the head IMU (MPU-6050) isn't answering; check its wires")
        yaw, pitch, roll, motion, bias = float(parts[1]), float(parts[2]), float(parts[3]), parts[4], parts[5]
        if what in ("yaw", "pitch", "roll") and bias != "1":
            raise SkillError("the IMU is still learning its gyro offset; hold your head still for a second and try again")
        value = {"yaw": f"{yaw:.0f}", "pitch": f"{pitch:.0f}", "roll": f"{roll:.0f}", "motion": motion}[what]
        return value

    def wait(self, seconds):
        time.sleep(max(0, min(30, float(seconds))))
        return f"waited {seconds} s"

    def reply(self, text, topic=None):
        text = str(text)[:500]
        ok = self.link.publish(self.cmd_topic, text)
        if topic and topic != self.cmd_topic:
            if not SAFE_TOPIC.match(topic) or len(topic) > 64:
                raise SkillError(f"I won't publish on the topic {topic!r} (not a plain topic name)")
            ok = self.link.publish(topic, text) and ok
        if not ok:
            raise SkillError("MQTT isn't connected, so the reply couldn't be sent")
        self.web.answer("mqtt", text)
        return f"replied {text!r}" + (f" (also on {topic})" if topic else "")

    def identify(self):
        """Look through the camera and name the object (identify.py), honestly: "maybe ..." / "something I can't identify"."""
        if self.camera is None or self.identifier is None or not self.identifier.ready():
            raise SkillError("my object model isn't installed yet")
        try:                                       # privacy rule: the LED is on BEFORE the camera takes the picture
            Bridge.call("led_mode", LED_MODES["on"])
        except Exception:
            pass
        frame = self.camera.latest(max_age=0.5, wait=4.0, settled_s=1.0)
        if frame is None:
            raise SkillError(self.camera.error or "the camera gave no picture")
        try:
            phrase, info = self.identifier.name_it(frame)
        except FileNotFoundError as exc:
            raise SkillError(str(exc))
        self.state["last_seen"] = info
        self.log(f"identify: {phrase} {info['top3']} ({info['ms']} ms)")
        return phrase

    # ------------------------------------------------------------ the plan
    def run_plan(self, plan):
        values, results = {}, []
        for step in plan:
            skill = step.get("skill")
            text = self.fill(step["text"], values) if "text" in step else None
            if skill == "matrix_text":
                self.state["doing"] = f"showing {text!r} on the LED matrix"
                results.append(self.matrix_text(text))
            elif skill == "matrix_icon":
                self.state["doing"] = f"showing the {step['icon']} icon"
                results.append(self.matrix_icon(step["icon"]))
            elif skill == "led":
                results.append(self.led(step["mode"]))
            elif skill == "say":
                self.state["doing"] = f"saying {text!r}"
                results.append(self.say(text))
            elif skill == "imu":
                self.state["doing"] = f"reading the {step['what']}"
                values[step["what"]] = self.imu(step["what"])
                results.append(f"{step['what']} = {values[step['what']]}")
            elif skill == "identify":
                self.state["doing"] = "looking through the camera"
                values["object"] = self.identify()
                results.append(f"object = {values['object']}")
            elif skill == "wait":
                self.state["doing"] = f"waiting {step['seconds']} s"
                results.append(self.wait(step["seconds"]))
            elif skill == "reply":
                self.state["doing"] = "sending the reply"
                results.append(self.reply(text, step.get("topic")))
            elif skill == "status":
                results.append(self.reply(self.status_text()))
            elif skill == "cannot_do":
                results.append(self.reply("Sorry, I can't do that. " + step.get("reason", "")))
            else:
                raise SkillError(f"unknown skill {skill!r}")
        return results
