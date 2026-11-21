"""A route = the list of steps Hudson types in on the /train page.

    {"name": "route1",
     "segments": [{"type": "walk", "count": 5},
                  {"type": "turn", "dir": "left"},
                  {"type": "stairs", "dir": "down", "count": 5},
                  {"type": "turn", "dir": "right"},
                  {"type": "walk", "count": 12},
                  {"type": "arrive"}]}

Segment types:
    walk    count = steps
    turn    dir = left / right / around
    stairs  dir = up / down, count = stairs (one step per stair)
    arrive  always last (added automatically): "you have arrived"

Each segment is one action the guide can give; the behavior cloning network
picks which one the person is on (its index k). Saved as data/<route>/route.json.
"""

import json
import re

import settings

TYPES = ("walk", "turn", "stairs", "arrive")
TURN_DIRS = ("left", "right", "around")
STAIR_DIRS = ("up", "down")
ICONS = {"walk": "↑", ("turn", "left"): "↰", ("turn", "right"): "↱", ("turn", "around"): "↶",
         ("stairs", "up"): "↗", ("stairs", "down"): "↘", "arrive": "★"}


def route_dir(name=settings.DEFAULT_ROUTE):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise ValueError(f"bad route name {name!r}")
    return settings.DATA_DIR / name


def clean(segments):
    """Check and tidy a segment list from the web page; always ends with one 'arrive'."""
    out = []
    for s in segments:
        t = s.get("type")
        if t == "arrive":
            continue
        if t == "walk":
            n = int(s.get("count", 0))
            if not 1 <= n <= 1000:
                raise ValueError("a walk needs a step count from 1 to 1000")
            out.append({"type": "walk", "count": n})
        elif t == "turn":
            d = s.get("dir")
            if d not in TURN_DIRS:
                raise ValueError("a turn must be left, right or around")
            out.append({"type": "turn", "dir": d})
        elif t == "stairs":
            d, n = s.get("dir"), int(s.get("count", 0))
            if d not in STAIR_DIRS or not 1 <= n <= 300:
                raise ValueError("stairs need up/down and a stair count from 1 to 300")
            out.append({"type": "stairs", "dir": d, "count": n})
        else:
            raise ValueError(f"unknown segment type {t!r}")
    if not out:
        raise ValueError("the route is empty")
    return out + [{"type": "arrive"}]


def structure(segments):
    """What can't change once walks exist (types and directions, not counts)."""
    return [(s["type"], s.get("dir")) for s in segments]


def load(name=settings.DEFAULT_ROUTE):
    path = route_dir(name) / "route.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save(name, segments):
    folder = route_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "segments": clean(segments)}
    (folder / "route.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def icon(seg):
    return ICONS.get((seg["type"], seg.get("dir")), ICONS.get(seg["type"], ""))


def text(seg, remaining=None):
    """Instruction text, e.g. 'Walk 5 steps', 'Turn left', 'Go down 3 more stairs'."""
    t = seg["type"]
    if t == "walk":
        n = seg["count"] if remaining is None else remaining
        more = "" if remaining is None or remaining == seg["count"] else " more"
        return f"Walk {n}{more} step{'s' if n != 1 else ''}"
    if t == "turn":
        return "Turn around" if seg["dir"] == "around" else f"Turn {seg['dir']}"
    if t == "stairs":
        n = seg["count"] if remaining is None else remaining
        more = "" if remaining is None or remaining == seg["count"] else " more"
        return f"Go {seg['dir']} {n}{more} stair{'s' if n != 1 else ''}"
    return "You have arrived"


def short(seg):
    """Short label for lists: '5 steps', 'left', 'down 5', 'arrive'."""
    t = seg["type"]
    if t == "walk":
        return f"walk {seg['count']}"
    if t == "turn":
        return f"turn {seg['dir']}"
    if t == "stairs":
        return f"{seg['dir']} {seg['count']} stairs"
    return "arrive"
