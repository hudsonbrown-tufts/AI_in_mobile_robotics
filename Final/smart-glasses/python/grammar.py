"""GBNF grammars for llama.cpp (Stage 3): the model can ONLY write a well-formed plan.

llama.cpp picks the next token among those the grammar still allows, so with
these the model physically cannot:
  - write broken JSON or anything outside the plan;
  - use a skill that doesn't exist, or a bad argument (an icon, IMU axis or LED
    mode not on the list, a wait over 30 s);
  - mix cannot_do with other steps, or write more than MAX_STEPS steps;
  - put a placeholder other than {yaw} {pitch} {roll} {motion} {object} in text.
What the grammar can't check (a value used before it's found, or found and never
used) is checked afterwards by skills_spec.check_plan.

Both grammars are built from skills_spec.SKILLS, so they can't drift from the checker.
"""

from skills_spec import MAX_STEPS, SKILLS

PLACEHOLDERS = ["yaw", "pitch", "roll", "motion", "object"]


def _alts(values):
    return " | ".join(f'"{v}"' for v in values)


def _common():
    ph = " | ".join(f'"{{{p}}}"' for p in PLACEHOLDERS)
    # text: printable characters except quote, backslash and braces, plus the placeholders
    return [
        r'str ::= "\"" piece+ "\""',
        r'piece ::= [^"\\{}\x00-\x1f] | ph',
        f"ph ::= {ph}",
        'secs ::= [1-9] | [12] [0-9] | "30"',
    ]


def _arg_rule(name, k, kind, quoted=False):
    """(rule name, rule line or None). GBNF rule names may only use letters, digits and '-'."""
    if isinstance(kind, list):
        rule = f"{name}-{k}".replace("_", "-")
        vals = " | ".join(rf'"\"{v}\""' for v in kind) if quoted else _alts(kind)
        return rule, f"{rule} ::= {vals}"
    return {"text": "str", "seconds": "secs"}[kind], None


def compact():
    lines, steps = [], []
    for name, (args, _) in SKILLS.items():
        if name == "cannot_do":
            continue
        parts = [f'"{name}"']
        for k, kind in args.items():
            rule, extra = _arg_rule(name, k, kind)
            if extra:
                lines.append(extra)
            parts.append(f'" " {rule}')
        steps.append(" ".join(parts))
    head = [
        "root ::= refuse | steps",
        'refuse ::= "cannot_do " str',
        f'steps ::= step ("; " step){{0,{MAX_STEPS - 1}}}',
        "step ::= " + " | ".join(steps),
    ]
    return "\n".join(head + lines + _common()) + "\n"


def json_format():
    lines, steps = [], []
    for name, (args, _) in SKILLS.items():
        if name == "cannot_do":
            continue
        parts = [rf'"{{\"skill\": \"{name}\""']
        for k, kind in args.items():
            rule, extra = _arg_rule(name, k, kind, quoted=True)   # JSON: the allowed words in quotes
            if extra:
                lines.append(extra)
            parts.append(rf'", \"{k}\": " {rule}')
        parts.append('"}"')
        steps.append(" ".join(parts))
    head = [
        r'root ::= "{\"plan\": [" (refuse | steps) "]}"',
        r'refuse ::= "{\"skill\": \"cannot_do\", \"reason\": " str "}"',
        f'steps ::= step (", " step){{0,{MAX_STEPS - 1}}}',
        "step ::= " + " | ".join(steps),
    ]
    return "\n".join(head + lines + _common()) + "\n"


GBNF = {"compact": compact(), "json": json_format()}

if __name__ == "__main__":
    for fmt, g in GBNF.items():
        print(f"# ---- {fmt}\n{g}")
