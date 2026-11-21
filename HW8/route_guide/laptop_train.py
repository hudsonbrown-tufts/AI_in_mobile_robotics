"""Train the route guide on the laptop (PyTorch) and send the model to the board.

The guide runs on the UNO Q and can train there too (the Train button, numpy).
Use this instead if that's too slow, or to keep a copy of the walks:
  1. downloads the route and every walk from the board's guide server
     (http://<board>:8080) into data/<route>/ on the laptop (a backup; walks
     deleted on the board are moved to data/<route>/removed_on_board/);
  2. trains with train_policy.py (PyTorch, same steps and report as on the board);
  3. uploads the model to the board, which installs it at once (the old one is
     kept in its model_history/), and keeps a copy here.

    .venv/Scripts/python HW8/route_guide/laptop_train.py
    .venv/Scripts/python HW8/route_guide/laptop_train.py --url http://10.247.137.108:8080 --download-only
"""

import argparse
import importlib.util
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

GUIDE = Path(__file__).resolve().parent
sys.path.insert(0, str(GUIDE))
import route as R  # noqa: E402


def board_urls():
    """http://<host>:8080 for every address in tools/board_secrets.py HOSTS."""
    secrets = GUIDE.parent.parent / "tools" / "board_secrets.py"
    spec = importlib.util.spec_from_file_location("_bs", secrets)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [f"http://{h}:8080" for h in mod.HOSTS]


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def find_board(url):
    for u in ([url] if url else board_urls()):
        try:
            json.loads(get(u + "/api/export", timeout=3))
            return u
        except Exception:
            print(f"  no route guide at {u}")
    sys.exit("Couldn't reach the route guide on the board. Is it running? (python HW8/route_guide/deploy_guide.py --logs)")


def download(base, route_name):
    info = json.loads(get(base + "/api/export"))
    if info["route_name"] != route_name:
        print(f"Note: the board's guide is on route '{info['route_name']}', downloading that one.")
        route_name = info["route_name"]
    if info["recording"]:
        print("A walk is being recorded on the board right now: it's skipped.")
    folder = R.route_dir(route_name)
    walks_dir = folder / "walks"
    walks_dir.mkdir(parents=True, exist_ok=True)
    (folder / "route.json").write_text(json.dumps(info["route"], indent=1), encoding="utf-8")
    names = []
    for w in info["walks"]:
        name = w["name"]
        try:
            data = get(base + "/api/export/walk?name=" + urllib.parse.quote(name), timeout=60)
        except Exception as exc:
            print(f"  {name}: skipped ({exc})")
            continue
        (walks_dir / f"{name}.jsonl").write_bytes(data)
        meta = {k: v for k, v in w.items() if k != "name"}
        (walks_dir / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        names.append(name)
        print(f"  {name}: {len(data) / 1e6:.2f} MB, {w.get('mode', '?')}")
    removed = folder / "removed_on_board"
    for p in sorted(walks_dir.glob("walk_*.jsonl")):
        if p.stem not in names:
            removed.mkdir(exist_ok=True)
            for q in (p, p.with_suffix(".json")):
                if q.exists():
                    shutil.move(str(q), str(removed / q.name))
            print(f"  {p.stem}: not on the board any more, moved to {removed.name}/")
    return route_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="the guide server, e.g. http://10.247.137.108:8080 (default: tools/board_secrets HOSTS)")
    ap.add_argument("--route", default="route1")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--no-upload", action="store_true", help="train here but don't send the model to the board")
    args = ap.parse_args()
    base = find_board(args.url)
    print(f"Route guide at {base}")
    route_name = download(base, args.route)
    if args.download_only:
        return
    import train_policy as T                          # PyTorch loads here
    model_json, report = T.train_all(route_name, backend="torch")
    T.install(route_name, model_json, report)         # laptop copy
    if args.no_upload:
        return
    body = json.dumps({"model": model_json, "report": report}).encode()
    req = urllib.request.Request(base + "/api/model", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            print(f"Uploaded: the board now uses the model made {json.loads(r.read())['created']}")
    except urllib.error.HTTPError as e:
        sys.exit(f"Upload refused: {json.loads(e.read() or b'{}').get('error', e)}")


if __name__ == "__main__":
    main()
