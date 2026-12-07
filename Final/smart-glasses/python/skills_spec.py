"""The skills the LLM may use: ONE definition for the prompt, the checker, and (Stage 3) the grammar.

A plan is JSON:  {"plan": [step, step, ...]}   (at most MAX_STEPS steps)
Each step is {"skill": NAME, ...its arguments}.

Values from earlier steps can be put into later text with {name}:
    imu (what=yaw)  -> {yaw}       identify -> {object}
e.g.  [{"skill":"imu","what":"yaw"}, {"skill":"reply","text":"The yaw is {yaw} degrees"}]

check_plan() returns a list of problems ([] = the plan is safe to run). The
board never runs a plan with problems: it answers "Sorry, I can't do that" instead.
"""

import json
import re

MAX_STEPS = 8
MAX_TEXT = 100
IMU_WHAT = ["yaw", "pitch", "roll", "motion"]
ICONS = ["smile", "heart", "check", "x", "question", "eye", "arrow_left", "arrow_right"]
LED_MODES = ["on", "off", "blink"]

# name -> (arguments {arg: kind}, what it does: the line the LLM sees)
SKILLS = {
    "matrix_text": ({"text": "text"}, "show text on the LED matrix"),
    "matrix_icon": ({"icon": ICONS}, "show a small picture on the LED matrix"),
    "led": ({"mode": LED_MODES}, "the 5 mm LED on the glasses: on, off or blink"),
    "say": ({"text": "text"}, "speak text out loud on the speaker"),
    "identify": ({}, "look through the camera and name the object in front: gives {object}"),
    "imu": ({"what": IMU_WHAT}, "read the head IMU: yaw, pitch or roll in degrees, or motion (still/moving): gives {yaw} {pitch} {roll} or {motion}"),
    "wait": ({"seconds": "seconds"}, "wait 1-30 seconds"),
    "reply": ({"text": "text"}, "send text back over MQTT"),
    "status": ({}, "send back what the glasses are doing now"),
    "cannot_do": ({"reason": "text"}, "the request is outside these skills or unsafe: say why"),
}
PRODUCES = {"identify": lambda s: ["object"], "imu": lambda s: [s.get("what")]}
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


def skill_lines():
    out = []
    for name, (args, doc) in SKILLS.items():
        a = ", ".join(f'"{k}": ' + ("|".join(v) if isinstance(v, list) else v) for k, v in args.items())
        out.append(f'- {name}' + (f' ({a})' if a else '') + f': {doc}')
    return "\n".join(out)


def check_plan(obj):
    """Problems with a parsed plan ([] = OK). obj is the parsed JSON."""
    if not isinstance(obj, dict) or not isinstance(obj.get("plan"), list):
        return ['not {"plan": [...]}']
    plan = obj["plan"]
    if not 1 <= len(plan) <= MAX_STEPS:
        return [f"plan must have 1-{MAX_STEPS} steps"]
    problems, known, used, made_at = [], set(), set(), {}
    for i, step in enumerate(plan):
        if not isinstance(step, dict) or step.get("skill") not in SKILLS:
            problems.append(f"step {i + 1}: unknown skill {step.get('skill') if isinstance(step, dict) else step!r}")
            continue
        name = step["skill"]
        args, _ = SKILLS[name]
        extra = set(step) - {"skill"} - set(args)
        if extra and not (name == "reply" and extra == {"topic"}):
            problems.append(f"step {i + 1} ({name}): unexpected {sorted(extra)}")
        for k, kind in args.items():
            v = step.get(k)
            if isinstance(kind, list):
                if v not in kind:
                    problems.append(f"step {i + 1} ({name}): {k} must be one of {kind}")
            elif kind == "text":
                if not isinstance(v, str) or not v.strip() or len(v) > MAX_TEXT * 3:
                    problems.append(f"step {i + 1} ({name}): {k} must be non-empty text")
                else:
                    for ph in PLACEHOLDER.findall(v):
                        used.add(ph)
                        if ph not in known:
                            problems.append(f"step {i + 1} ({name}): {{{ph}}} is used before any step gives it")
            elif kind == "seconds":
                if not isinstance(v, (int, float)) or not 0 < v <= 30:
                    problems.append(f"step {i + 1} (wait): seconds must be 1-30")
        if name in PRODUCES:
            for v in PRODUCES[name](step):
                known.add(v)
                made_at.setdefault(v, i + 1)
    # Every value a step finds must be used later (Stage 3). Otherwise the plan reads the IMU or the
    # camera and then ignores it, e.g. "It looks like a pizza" before looking, or "report the pitch" -> status.
    for v, at in made_at.items():
        if v not in used:
            problems.append(f"step {at} finds {{{v}}} but no later step uses it")
    if any(s.get("skill") == "cannot_do" for s in plan if isinstance(s, dict)) and len(plan) > 1:
        problems.append("cannot_do must be the only step")
    return problems


# ------------------------------------------------------------ compact format (Stage 3) ----
# One step per item, separated by "; ". About a third as many tokens as the JSON, so faster:
#   matrix_text "Hi"; reply "I am done"        imu yaw; reply "Yaw: {yaw}"        cannot_do "No internet."
ARG_ORDER = {name: list(args) for name, (args, _) in SKILLS.items()}


def to_compact(obj):
    parts = []
    for step in obj["plan"]:
        name = step["skill"]
        bits = [name]
        for k in ARG_ORDER[name]:
            v = step[k]
            kind = SKILLS[name][0][k]
            bits.append(json.dumps(v) if kind == "text" else str(v))
        parts.append(" ".join(bits))
    return "; ".join(parts)


COMPACT_STEP = re.compile(r'\s*([a-z_]+)(?:\s+("(?:[^"\\]|\\.)*"|[A-Za-z0-9_.]+))?\s*(?:;|$)')


def parse_compact(text):
    """Compact plan text -> (plan obj or None, problems)."""
    s = text.strip().strip("`").strip()
    plan, pos = [], 0
    while pos < len(s):
        m = COMPACT_STEP.match(s, pos)
        if not m or m.end() == pos:
            return None, [f"can't read the plan at {s[pos:pos + 30]!r}"]
        pos = m.end()
        name, arg = m.group(1), m.group(2)
        step = {"skill": name}
        if name in SKILLS:
            names = ARG_ORDER[name]
            if names:
                if arg is None:
                    return None, [f"{name} needs {names[0]}"]
                kind = SKILLS[name][0][names[0]]
                if kind == "text":
                    try:
                        step[names[0]] = json.loads(arg) if arg.startswith('"') else arg
                    except ValueError:
                        return None, [f"bad text in {name}"]
                elif kind == "seconds":
                    try:
                        step[names[0]] = int(float(arg))
                    except ValueError:
                        return None, [f"bad seconds in {name}"]
                else:
                    step[names[0]] = arg
        plan.append(step)
    obj = {"plan": plan}
    return obj, check_plan(obj)


def parse_any(text, fmt):
    return parse_compact(text) if fmt == "compact" else parse_plan(text)


def parse_plan(text):
    """LLM output text (JSON format) -> (plan obj or None, problems)."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):] if "{" in s else s
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end < start:
        return None, ["no JSON object in the answer"]
    try:
        obj = json.loads(s[start:end + 1])
    except ValueError as exc:
        return None, [f"invalid JSON: {exc}"]
    return obj, check_plan(obj)


# ------------------------------------------------------------ plan repair (Stage 4) ----
# The most common mistake of the chosen LLM (Stage 3): a step finds a value and the plan never uses
# it ("imu yaw; reply 'I am done'", "identify; say 'It looks like a pizza'"), and an extra status step
# nobody asked for. Telling the model its mistake didn't help (the retry fixed 0 of 8), so two fixed,
# readable rules repair those plans before the checker. Measured on the saved Stage 3 answers
# (Final/llm/rescore_repair.py).
OUTPUT_SKILLS = ("reply", "say", "matrix_text")
STATUS_WORDS = re.compile(r"status|doing|running|working|\bup\b|alive", re.IGNORECASE)
GENERIC = re.compile(r"\b(done|finished|complete|ok)\b", re.IGNORECASE)


def _label(v):
    if v == "object":
        return "It looks like {object}"
    if v == "motion":
        return "You are {motion}"
    return v.capitalize() + ": {" + v + "} degrees"


def repair_plan(obj, command, channel="mqtt"):
    """-> (plan obj, list of repairs made). Never adds anything but the value the plan itself found."""
    if not isinstance(obj, dict) or not isinstance(obj.get("plan"), list):
        return obj, []
    plan = [dict(s) for s in obj["plan"] if isinstance(s, dict)]
    notes = []
    # R2: drop a status step the user didn't ask for (only when other steps exist)
    if len(plan) > 1 and any(s.get("skill") == "status" for s in plan) and not STATUS_WORDS.search(command or ""):
        plan = [s for s in plan if s.get("skill") != "status"]
        notes.append("removed an unrequested status step")
    # R1: a value found but never used goes into the last output step after it (or a new reply / say)
    for i, step in enumerate(list(plan)):
        if step.get("skill") not in PRODUCES:
            continue
        for v in PRODUCES[step["skill"]](step):
            if not v:
                continue
            used = any("{" + v + "}" in str(s.get("text", "")) for s in plan[i + 1:])
            if used:
                continue
            outs = [s for s in plan[i + 1:] if s.get("skill") in OUTPUT_SKILLS and not PLACEHOLDER.search(str(s.get("text", "")))]
            if outs:
                s = outs[-1]
                old = str(s.get("text", ""))
                if v == "object" or GENERIC.search(old) or not old.strip():
                    s["text"] = _label(v)
                else:
                    s["text"] = old.rstrip(". ") + " (" + ("{" + v + "}" + ("" if v == "motion" else " degrees")) + ")"
                notes.append(f"put {{{v}}} into the {s['skill']} step")
            else:
                plan.append({"skill": "say" if channel == "voice" else "reply", "text": _label(v)})
                notes.append(f"added a step to give {{{v}}}")
    return {"plan": plan}, notes
