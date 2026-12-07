"""What counts as a right answer for each test-photo label (written BEFORE running any model).

ACCEPT[label] = vocabulary keys (vocab.json) that are a correct name for it: the object itself,
a more specific kind (armchair for chair), or a correct general word a blind user would be
fine hearing (bottle for water bottle). The VLMs answer in free text, so for them the
accepted words are these keys' synonyms, matched as whole words (vlm_words()).
junk_* photos have no right name: the right answer is "I'm not sure".
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

ACCEPT = {
    "backpack": ["backpack"],
    "chair": ["chair", "armchair", "folding_chair", "office_chair", "deck_chair", "highchair"],
    "charger": ["charger", "phone_charger", "power_adapter", "charging_cable", "usb_cable"],
    "computer mouse": ["mouse_(computer_equipment)"],
    "door": ["door", "door_handle", "doorknob"],
    "eraser": ["eraser"],
    "flashlight": ["flashlight"],
    "glass": ["glass_(drink_container)", "shot_glass", "wineglass", "flute_glass"],
    "glasses": ["spectacles", "sunglasses", "safety_glasses", "goggles"],
    "iron": ["iron_(for_clothing)"],
    "keyboard": ["computer_keyboard"],
    "keys": ["key", "house_keys", "car_keys", "key_ring"],
    "laptop": ["laptop_computer"],
    "light switch": ["light_switch"],
    "marker": ["marker", "whiteboard_marker", "highlighter"],
    "phone": ["cellular_telephone", "telephone"],
    "pill bottle": ["pill_bottle", "medicine_bottle", "prescription_bottle"],
    "scissors": ["scissors"],
    "screwdriver": ["screwdriver"],
    "shoe": ["shoe", "boot", "sandal_(type_of_shoe)", "slipper_(footwear)"],
    "stapler": ["stapler_(stapling_machine)"],
    "stool": ["stool", "step_stool", "footstool", "music_stool"],
    "table": ["table", "dining_table", "kitchen_table", "coffee_table", "desk"],
    "tape": ["tape_(sticky_cloth_or_paper)", "duct_tape"],
    "tape measure": ["tape_measure"],
    "tennis ball": ["tennis_ball", "ball"],
    "trash can": ["trash_can", "recycling_bin"],
    "wallet": ["wallet"],
    "water bottle": ["water_bottle", "bottle"],
    "water fountain": ["water_fountain", "drinking_fountain"],
}


def vocab():
    return json.loads((HERE / "vocab.json").read_text(encoding="utf-8"))


def check():
    keys = {v["key"] for v in vocab()}
    missing = {lab: [k for k in ks if k not in keys] for lab, ks in ACCEPT.items()}
    return {lab: m for lab, m in missing.items() if m}


def vlm_words(label):
    """Whole-word phrases that count as right in a free-text answer."""
    by_key = {v["key"]: v for v in vocab()}
    words = {label}
    for k in ACCEPT.get(label, []):
        v = by_key.get(k)
        if v:
            words.update(n.lower() for n in v["names"] + [v["spoken"]])
        words.add(k.split("_(")[0].replace("_", " "))
    return sorted(words, key=len, reverse=True)


def text_matches(answer, label):
    a = " " + re.sub(r"[^a-z0-9 ]+", " ", answer.lower()) + " "
    for w in vlm_words(label):
        w = re.escape(w.lower())
        if re.search(rf" {w}(s|es)? ", a):
            return True
    return False


if __name__ == "__main__":
    print("accepted keys not in the vocabulary:", check() or "none")
