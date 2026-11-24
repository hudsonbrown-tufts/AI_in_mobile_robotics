"""Put the route guide on the UNO Q and (re)start it.

The guide runs in its own Docker container, "route-guide", next to the stair
step tracker app (which keeps running: App Lab only allows one app at a time,
but this isn't an App Lab app). It is set to restart by itself, so it starts
when the board boots, like the MQTT broker from HW6. It uses the board's
network directly (port 8080), so phones open http://<board>:8080/train and /guide.

On the board:
    ~/route_guide/app    the code (copied here; mounted read-only into the container)
    ~/route_guide/data   routes, walks and models (kept across deploys and rebuilds)
    ~/route_guide/build  the Dockerfile (image "route-guide": python + numpy + paho-mqtt)

This uses tools/deploy.py's functions to find the board and copy files, like
every other deploy in this repo.

    python HW8/route_guide/deploy_guide.py                     # copy code, build image if needed, restart
    python HW8/route_guide/deploy_guide.py --push-data route1  # also copy the laptop's route1 data
    python HW8/route_guide/deploy_guide.py --rebuild           # rebuild the image (new packages)
    python HW8/route_guide/deploy_guide.py --logs              # just show the container's log
    python HW8/route_guide/deploy_guide.py --stop              # stop and remove the container
"""

import argparse
import sys
from pathlib import Path

GUIDE = Path(__file__).resolve().parent
REPO = GUIDE.parent.parent
sys.path.insert(0, str(REPO / "tools"))
import deploy as D  # noqa: E402  (tools/deploy.py: find_board, push, remote, board_ip)

HOME = "/home/arduino/route_guide"
CODE = ["settings.py", "route.py", "features.py", "policy.py", "train_policy.py", "server.py"]
CONTAINER = "route-guide"
IMAGE = "route-guide"


def sh(board, cmd, check=False, timeout=600):
    r = D.remote(board, cmd, check=check, timeout=timeout)
    return r


def out(board, cmd, timeout=60):
    r = D.remote(board, cmd, check=False, quiet=True, timeout=timeout)
    return r.stdout.decode(errors="replace").strip() if r is not None and r.returncode == 0 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default="route1", help="the route the guide opens with")
    ap.add_argument("--push-data", metavar="ROUTE", help="copy the laptop's data/ROUTE to the board")
    ap.add_argument("--force", action="store_true", help="with --push-data: even if the board already has walks")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()

    board = D.find_board()
    if args.logs:
        sh(board, f"docker logs --tail 40 {CONTAINER}")
        return
    if args.stop:
        sh(board, f"docker rm -f {CONTAINER}")
        return

    sh(board, f"mkdir -p {HOME}/app {HOME}/data {HOME}/build", check=True)
    print("Copying the code ...", flush=True)
    D.push(board, [str(GUIDE / f) for f in CODE] + [str(GUIDE / "web"),
                                                     str(REPO / "HW8" / "stair_step_tracker" / "mqttlib.py")],
           f"{HOME}/app")
    D.push(board, [str(GUIDE / "docker" / "Dockerfile")], f"{HOME}/build")

    if args.push_data:
        local = GUIDE / "data" / args.push_data
        if not (local / "route.json").exists():
            sys.exit(f"No route data at {local}")
        on_board = out(board, f"ls {HOME}/data/{args.push_data}/walks 2>/dev/null | grep -c jsonl")
        if on_board and on_board != "0" and not args.force:
            sys.exit(f"The board already has {on_board} walks of {args.push_data}: not overwriting them "
                     "(add --force to merge the laptop's files over them).")
        print(f"Copying data/{args.push_data} ({sum(f.stat().st_size for f in local.rglob('*') if f.is_file()) / 1e6:.1f} MB) ...",
              flush=True)
        D.push(board, [str(local)], f"{HOME}/data")

    has_image = out(board, f"docker image inspect {IMAGE} --format ok 2>/dev/null") == "ok"
    if args.rebuild or not has_image:
        print("Building the image on the board (python + numpy + paho-mqtt; needs internet; a few minutes the "
              "first time) ...", flush=True)
        r = sh(board, f"docker build -t {IMAGE} {HOME}/build", timeout=1800)
        if r is None or r.returncode != 0:
            sys.exit("docker build failed (is the board online? check its clock: python tools/deploy.py --cmd date)")

    uid = out(board, "id -u") or "1000"
    gid = out(board, "id -g") or "1000"
    sh(board, f"docker rm -f {CONTAINER} >/dev/null 2>&1; "
              f"docker run -d --name {CONTAINER} --restart unless-stopped --network host "
              f"--user {uid}:{gid} -e ROUTE_GUIDE_ROUTE={args.route} "
              f"-v {HOME}/app:/app:ro -v {HOME}/data:/data {IMAGE}", check=True)
    sh(board, f"sleep 4; docker logs --tail 20 {CONTAINER}")
    ip = D.board_ip(board)
    if ip == "10.42.0.1":
        print("\n(The board is hosting its own WiFi; see board_wifi.py.)")
    elif ip:
        print("\n(The board is on an outside WiFi. To have it host its own: python HW8/route_guide/board_wifi.py hotspot)")
    if ip:
        print(f"\nOn the phone (same WiFi as the board):  http://{ip}:8080/train   and   http://{ip}:8080/guide")


if __name__ == "__main__":
    main()
