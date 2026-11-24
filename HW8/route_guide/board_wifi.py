"""Switch the UNO Q between hosting its own WiFi (hotspot) and joining a WiFi (client).

In hotspot mode the board makes its own network, so the phone joins the board
directly and the route guide needs no outside WiFi:

    WiFi name / password:  HOTSPOT_SSID / HOTSPOT_PASSWORD in tools/board_secrets.py
    website:               http://10.42.0.1:8080/train   and   http://10.42.0.1:8080/guide

Everything the guide needs is on the board (the MQTT broker, the stair step
tracker, the route-guide container), so nothing else changes. The board's WiFi
chip has one radio: in hotspot mode it is NOT on Tufts_Robot, so it has no
internet (fine for walking; `deploy_guide.py --rebuild` and App Lab updates need
client mode). To reach it from the laptop, join the board's WiFi; deploy.py
tries 10.42.0.1 first.

The hotspot starts by itself when the board boots (it has the highest
autoconnect priority) until you switch back with `client`.

    python HW8/route_guide/board_wifi.py status
    python HW8/route_guide/board_wifi.py hotspot             # host the WiFi from now on (also after reboots)
    python HW8/route_guide/board_wifi.py hotspot --test 90   # host it for 90 s, then go back (a dry run)
    python HW8/route_guide/board_wifi.py client              # back to Tufts_Robot (laptop must be on the hotspot)
    python HW8/route_guide/board_wifi.py client --wifi "Keeb Haus 5g"

The switch drops the ssh connection, so it runs as a small script left behind on
the board (~/route_guide/wifi_switch.sh, log in ~/route_guide/wifi_switch.log).
If a switch fails it goes back to the mode it came from, so the board is never
left off every network. (If it ever is: plug in USB; deploy.py uses adb first.)
"""

import argparse
import secrets
import shlex
import string
import sys
import tempfile
from pathlib import Path

GUIDE = Path(__file__).resolve().parent
REPO = GUIDE.parent.parent
sys.path.insert(0, str(REPO / "tools"))
import deploy as D  # noqa: E402  (tools/deploy.py: find_board, push, remote)

HOME = "/home/arduino/route_guide"
HOTSPOT = "route-guide-hotspot"         # the NetworkManager connection name
HOTSPOT_IP = "10.42.0.1"
DEFAULT_CLIENT = "Tufts_Robot"
SECRETS = REPO / "tools" / "board_secrets.py"


def hotspot_login():
    """SSID and password from board_secrets.py; makes a random password the first time."""
    import board_secrets as S
    ssid = getattr(S, "HOTSPOT_SSID", None) or f"{getattr(S, 'BOARD_NAME', 'unoq')}-guide"
    password = getattr(S, "HOTSPOT_PASSWORD", None)
    if not password:
        password = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(10))
        with open(SECRETS, "a", encoding="utf-8") as f:
            f.write("\n# The board's own WiFi (HW8/route_guide/board_wifi.py hotspot)\n"
                    f"HOTSPOT_SSID = {ssid!r}\nHOTSPOT_PASSWORD = {password!r}\n")
        print(f"Saved a new hotspot password in {SECRETS.relative_to(REPO)}")
    if len(password) < 8:
        sys.exit("HOTSPOT_PASSWORD must be at least 8 characters (WPA2)")
    return ssid, password


def out(board, cmd):
    r = D.remote(board, cmd, check=False, quiet=True, timeout=30)
    return r.stdout.decode(errors="replace").strip() if r is not None and r.returncode == 0 else ""


def active_wifi(board):
    for line in out(board, "nmcli -t -f NAME,TYPE con show --active").splitlines():
        name, _, kind = line.rpartition(":")
        if kind == "802-11-wireless":
            return name.replace("\\:", ":")
    return ""


SCRIPT_HEAD = """#!/bin/sh
# Left on the board by HW8/route_guide/board_wifi.py; runs detached because it drops ssh.
log() {{ echo "$(date +%T) $*"; }}
HOTSPOT={hotspot}
sleep 3                                   # let the ssh command return first
"""

HOTSPOT_BODY = """BACK={back}
log "hotspot: making {ssid}"
nmcli con delete "$HOTSPOT" >/dev/null 2>&1
nmcli con add type wifi ifname wlan0 con-name "$HOTSPOT" ssid {ssid} \\
    802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \\
    wifi-sec.key-mgmt wpa-psk wifi-sec.psk {password} wifi-sec.proto rsn \\
    wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.pmf disable \\
    ipv4.method shared ipv4.addresses {ip}/24 ipv6.method disabled \\
    connection.autoconnect yes connection.autoconnect-priority 100
if nmcli --wait 30 con up "$HOTSPOT"; then
    log "hotspot: up at {ip}"
else
    log "hotspot: FAILED, going back to $BACK"
    nmcli con modify "$HOTSPOT" connection.autoconnect no
    nmcli --wait 60 con up "$BACK"
    exit 1
fi
if [ {test} -gt 0 ]; then
    log "test: checking, then going back to $BACK in {test} s"
    nmcli -t -f GENERAL.STATE,IP4.ADDRESS dev show wlan0
    # Restart the guide while there is no outside network, like at boot, then fetch the page.
    docker restart route-guide >/dev/null && sleep 8
    log "test: route-guide is $(docker inspect -f '{{{{.State.Status}}}} (restarts {{{{.RestartCount}}}})' route-guide)"
    if python3 -c "import urllib.request; urllib.request.urlopen('http://{ip}:8080/train', timeout=5)"; then
        log "test: OK, http://{ip}:8080/train answers"
    else
        log "test: FAILED, http://{ip}:8080/train does not answer"; docker logs --tail 15 route-guide
    fi
    sleep {test}
    nmcli con modify "$HOTSPOT" connection.autoconnect no
    nmcli --wait 60 con up "$BACK" && log "test: back on $BACK" || log "test: couldn't rejoin $BACK"
fi
"""

CLIENT_BODY = """WIFI={wifi}
log "client: joining $WIFI"
nmcli con modify "$HOTSPOT" connection.autoconnect no 2>/dev/null
if nmcli --wait 60 con up "$WIFI"; then
    log "client: on $WIFI"
else
    log "client: couldn't join $WIFI, hosting the hotspot again"
    nmcli con modify "$HOTSPOT" connection.autoconnect yes
    nmcli --wait 30 con up "$HOTSPOT"
fi
"""


def run_detached(board, script):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wifi_switch.sh"
        path.write_text(script, encoding="utf-8", newline="\n")
        D.remote(board, f"mkdir -p {HOME}", check=True, quiet=True, timeout=30)
        D.push(board, [str(path)], HOME)
    D.remote(board, f"chmod 700 {HOME}/wifi_switch.sh; "
                    f"nohup setsid sh {HOME}/wifi_switch.sh > {HOME}/wifi_switch.log 2>&1 < /dev/null &",
             check=True, timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["hotspot", "client", "status"])
    ap.add_argument("--test", type=int, default=0, metavar="S",
                    help="hotspot: go back to the old WiFi after S seconds")
    ap.add_argument("--wifi", default=None,
                    help=f"client: the saved WiFi to join (default {DEFAULT_CLIENT}); "
                         "hotspot: where to go back to if it fails")
    args = ap.parse_args()

    board = D.find_board()
    current = active_wifi(board)
    print(f"The board's WiFi now: {current or '(none)'}")
    head = SCRIPT_HEAD.format(hotspot=shlex.quote(HOTSPOT))

    if args.mode == "status":
        print(out(board, "nmcli -t -f NAME,AUTOCONNECT,AUTOCONNECT-PRIORITY con show | grep -v '^br-\\|^docker\\|^lo:'"))
        print(out(board, f"ip -4 -br addr show wlan0; echo; tail -n 15 {HOME}/wifi_switch.log 2>/dev/null"))
        return

    if args.mode == "hotspot":
        ssid, password = hotspot_login()
        back = args.wifi or (current if current and current != HOTSPOT else DEFAULT_CLIENT)
        run_detached(board, head + HOTSPOT_BODY.format(
            back=shlex.quote(back), ssid=shlex.quote(ssid), password=shlex.quote(password),
            ip=HOTSPOT_IP, test=max(0, args.test)))
        print(f"\nSwitching in a few seconds; this ssh connection will drop. Fallback if it fails: {back}.")
        if args.test:
            print(f"Test mode: it goes back to {back} after about {args.test + 40} s; then run `status` for the log.")
        print(f"\nOn the phone, join WiFi  {ssid}  (password {password}), then open\n"
              f"    http://{HOTSPOT_IP}:8080/train   and   http://{HOTSPOT_IP}:8080/guide\n"
              "(If the phone says the WiFi has no internet, tell it to stay connected.)")
    else:
        wifi = args.wifi or DEFAULT_CLIENT
        run_detached(board, head + CLIENT_BODY.format(wifi=shlex.quote(wifi)))
        print(f"\nSwitching the board to {wifi}; this ssh connection will drop. Put the laptop back on {wifi}. "
              "If the board can't join it, it hosts the hotspot again.")


if __name__ == "__main__":
    main()
