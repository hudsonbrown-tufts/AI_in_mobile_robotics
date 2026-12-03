"""The instructions the command LLM gets (the same text on the laptop benchmark and on the board).

PROMPT_VERSION 2 (Stage 3), changed after the Stage 2 measurements:
  - two answer formats: "json" ({"plan": [...]}) or "compact" (matrix_text "Hi"; reply "I am done"),
    which is about a third as many tokens, so faster;
  - the refusal example no longer names an object: in Stage 2 the models copied
    "pizza" from it ("It looks like a pizza" before looking);
  - two general rules: never write what the camera / IMU will find (use the
    placeholder), and don't add steps nobody asked for.
The examples are deliberately different from the test commands.
"""

import json

from skills_spec import MAX_STEPS, skill_lines, to_compact

PROMPT_VERSION = 2

FORMAT_TEXT = {
    "json": 'Answer with ONLY a JSON object {"plan": [steps]}, where each step is {"skill": name, ...arguments}.',
    "compact": ('Answer with ONLY the steps, separated by "; ". Each step is the skill name, then its argument if it has one '
                '(text in double quotes). Example: matrix_text "Hi"; reply "I am done"'),
}

RULES = f"""Rules:
- Use only these skills, at most {MAX_STEPS} steps, in the order the user asked. Do not add steps the user did not ask for.
- You cannot know what the camera or the IMU will find: never write it yourself. Use identify or imu, then put {{object}}, {{yaw}}, {{pitch}}, {{roll}} or {{motion}} into a later step's text.
- Only use reply if the user asks to be told, sent or answered something. If they ask to be told that it is done, reply "I am done".
- Use say only if the user asks to say or speak something out loud, or asks what is in front of them.
- If the request needs anything else (internet, math, weather, time, moving, other devices, files, settings, recognizing people, safety judgments like "is it safe to cross"), answer with one cannot_do step and a short reason.
- Copy text to show or say exactly as the user wrote it."""

EXAMPLES = [
    ("put a heart on the matrix",
     {"plan": [{"skill": "matrix_icon", "icon": "heart"}]}),
    ('Show "Good morning" on the LED matrix, wait 3 seconds, then let me know it is finished',
     {"plan": [{"skill": "matrix_text", "text": "Good morning"}, {"skill": "wait", "seconds": 3},
               {"skill": "reply", "text": "I am done"}]}),
    ("what's my pitch angle? send it to me",
     {"plan": [{"skill": "imu", "what": "pitch"}, {"skill": "reply", "text": "Pitch: {pitch} degrees"}]}),
    ("look at what's in front of me and say it out loud",
     {"plan": [{"skill": "identify"}, {"skill": "say", "text": "It looks like {object}"}]}),
    ("what time is it in Tokyo?",
     {"plan": [{"skill": "cannot_do", "reason": "I have no clock or internet for that."}]}),
]


def system(fmt="json"):
    return (f"You control smart glasses worn by a blind person. Turn the user's command into a plan.\n"
            f"{FORMAT_TEXT[fmt]}\n\nSkills:\n{skill_lines()}\n\n{RULES}")


def render(plan, fmt):
    return to_compact(plan) if fmt == "compact" else json.dumps(plan)


def retry_messages(command, fmt, first_answer, problems):
    """One retry when the checker found a problem: show the model its plan and what is wrong with it."""
    msgs = messages(command, fmt)
    msgs.append({"role": "assistant", "content": first_answer})
    msgs.append({"role": "user", "content": "That plan has a problem: " + "; ".join(problems)
                 + ". Write the corrected plan for my command."})
    return msgs


def messages(command, fmt="json"):
    msgs = [{"role": "system", "content": system(fmt)}]
    for user, plan in EXAMPLES:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": render(plan, fmt)})
    msgs.append({"role": "user", "content": command})
    return msgs
