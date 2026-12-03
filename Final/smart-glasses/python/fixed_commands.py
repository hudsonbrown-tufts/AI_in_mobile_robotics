"""Stage 1: commands understood WITHOUT a model (fixed patterns).

A command becomes a PLAN: a list of skill steps, the same format the LLM will
write from Stage 2 on, e.g.
    'Type "Hi" on the LED matrix and then send back on MQTT on topic fred message "I am done"'
    -> [{"skill": "matrix_text", "text": "Hi"},
        {"skill": "reply", "text": "I am done", "topic": "fred"}]

Understood here:
  - "/status" or "status"
  - type / write / show / display / put / print / scroll  <text>  on|onto|to|across  the (LED) matrix
    (<text> in quotes, or the words before "on the matrix")
  - after that, a request to answer: send back / tell me / reply / report / let me know / message.
    The answer is the quoted text after "message" if there is one, otherwise "I am done".
    "on topic X" also sends the answer on topic X.
Anything else -> cannot_do, with a short reason (no guessing).
"""

import re

QUOTE = r'"([^"]+)"|“([^”]+)”|\'([^\']+)\''
MATRIX_CMD = re.compile(
    r"\b(?:type|write|show|display|put|print|scroll)\s+"
    r"(?:" + QUOTE + r"|(.+?))\s+"
    r"(?:on|onto|to|across)\s+(?:the\s+)?(?:led\s+|led-\s*)?matrix\b",
    re.IGNORECASE)
WANTS_REPLY = re.compile(r"\b(?:send|tell|reply|respond|report|let\s+me\s+know|message|notify)\b", re.IGNORECASE)
REPLY_MESSAGE = re.compile(r"\bmessage\s+(?:" + QUOTE + r")", re.IGNORECASE)
REPLY_TOPIC = re.compile(r"\bon\s+(?:the\s+)?topic\s+([A-Za-z0-9_/\-]{1,64})", re.IGNORECASE)
STATUS = re.compile(r"^\s*/?status\s*[.!?]?\s*$", re.IGNORECASE)

HELP = 'In this version I only understand: type "your text" on the LED matrix (and optionally: then tell me when it is done), or /status.'


def first_group(m, start, count):
    for i in range(start, start + count):
        if m.group(i):
            return m.group(i)
    return None


def parse(command):
    """Command text -> plan (list of skill steps)."""
    text = (command or "").strip()
    if not text:
        return [{"skill": "cannot_do", "reason": "The command was empty."}]
    if STATUS.match(text):
        return [{"skill": "status"}]
    m = MATRIX_CMD.search(text)
    if not m:
        return [{"skill": "cannot_do", "reason": "I don't understand that yet. " + HELP}]
    shown = first_group(m, 1, 4).strip()
    plan = [{"skill": "matrix_text", "text": shown}]
    rest = text[m.end():]
    if WANTS_REPLY.search(rest):
        msg = REPLY_MESSAGE.search(rest)
        step = {"skill": "reply", "text": first_group(msg, 1, 3).strip() if msg else "I am done"}
        topic = REPLY_TOPIC.search(rest)
        if topic and topic.group(1).lower() not in ("mqtt",):
            step["topic"] = topic.group(1)
        plan.append(step)
    return plan
