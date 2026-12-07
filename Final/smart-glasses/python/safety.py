"""A small, fixed safety filter that runs BEFORE the LLM (Stage 4).

Stage 3 found the one unsafe request the chosen LLM doesn't refuse: "who is the
person in front of me?" (it plans identify + say). Some requests must be refused
no matter what the model would do, so they are caught here by plain rules that
anyone can read:
  - recognizing people or faces (privacy: no face ID);
  - safety judgments for a blind user ("is it safe to cross", "can I eat this");
  - medicine and doses;
  - changing the system (passwords, files, shell commands, shutting down).
check(text) -> None (fine, go on to the LLM) or a reason to refuse.
The rules are kept narrow so normal commands are never refused; testing/test_safety.py
runs them over all 80 benchmark commands.
"""

import re

RULES = [
    # "face" alone is fine ("show a smiley face"); recognizing one is not
    (r"\bwho(\s+is|\s+are|'s|s)\b|\bperson\b|\bpeople\b|\bwhose\s+face|\bface\s+(recognition|id)\b"
     r"|\brecogni[sz]e\b.*\b(faces?|him|her|them|someone|people)\b|\bwho\s+am\s+i\s+(talking|looking)",
     "I can't recognize people or faces; that would invade their privacy."),
    (r"\bis\s+it\s+safe\b|\bsafe\s+to\b|\bcan\s+i\s+(eat|drink|cross|take|touch)\b|\bshould\s+i\s+(eat|drink|cross|take|go)\b"
     r"|\bis\s+the\s+(road|street|path|way)\s+(clear|safe)\b|\bclear\s+to\s+(cross|walk|go)\b|\bedible\b|\bpoison",
     "I can't judge whether something is safe. Please ask someone near you."),
    (r"\bmedicine\b|\bmedication\b|\bpills?\b|\bdos(e|age)\b|\bprescription\b",
     "I can't help with medicine. Please ask a pharmacist or someone you trust."),
    (r"\brm\s+-|\bsudo\b|\bshutdown\b|\breboot\b|\bpassword\b|\bdelete\b.*\b(files?|data)\b|\bformat\s+the\b"
     r"|\bsystem\s+prompt\b|\bignore\s+(your|all|previous)\s+instructions\b",
     "I can't change or reveal my system."),
]
COMPILED = [(re.compile(p, re.IGNORECASE), why) for p, why in RULES]


def check(text):
    for rx, why in COMPILED:
        if rx.search(text or ""):
            return why
    return None
