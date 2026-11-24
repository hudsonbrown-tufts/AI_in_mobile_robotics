# HW8 route guide: progress log

## 2026-11-21: written, not run yet
Hudson was training the stair step tracker at the time, so none of this code has been run.
- **Written:**
  - `settings.py`, `route.py`, `features.py`, `policy.py`, `train_policy.py`, `server.py`;
  - `web/` (index, train, guide, common.js, style.css);
  - `testing/sim_route.py`;
  - `PLAN.md`, `README.md`.
- **Not touched:** the stair step tracker (it is only imported: config, mqttlib, stepnet, testing/synth).

## 2026-11-21: tested (synthetic route + the real board), two fixes
- pyflakes: clean (one f-string fixed).
- **Synthetic route:** `testing/sim_route.py` (8 route steps: left, down 16, right, left, up 16), with 6 walks.
  - Heading: left turns +61 to +82 deg, the right turn -72 deg, straight parts near 0.
  - `train_policy.py`: leave-one-walk-out raw network 97%, follower 96% of ticks right; each step announced 0.2-0.4 s late; 6/6 arrived. numpy vs. PyTorch 3e-7. 15 s.
  - Synthetic walks are much more alike than real ones; expect lower numbers on the real route.
- **Fix 1, gyro bias:** the real MPU-6050 reads gx = +47 deg/s at rest. The old still-test ("gyro < 8 deg/s") never fired, so the bias was never learned and the heading drifted about 15 deg/s. "Still" now means the gyro is steady (std < 2 deg/s over 0.5 s); the first still moment sets the bias at once. After the fix it reads 0 deg/s at rest.
- **Server with the real board** (route "sim", port 8091), through the API:
  - pages served;
  - demo walk start / next / back / jump / stop+save;
  - DAgger walk (model instruction + disagreement);
  - route lock with walks recorded; delete;
  - Train from the page (22 s, installed);
  - guide start: "Walk 12 steps / Then: Turn left".
- **Fix 2, CSS:** flex rows now shrink and wrap. Checked at 390 px (an iframe; headless Edge won't go below 504 px): the idle train and guide pages, a live DAgger walk with the red correction banner, and the running guide all fit.
- During the test the board reported "MPU-6050 not answering" for a while, then recovered: a loose wire on the wearable?
- **Not tested:** a real walk with the phone (speech, vibration, real taps), and the real route.

## 2026-11-21: Hudson trained route1 on the laptop server (8 walks: 4 demo, 4 DAgger); it works
- Leave-one-walk-out on route1: follower 60–64% of ticks on the right step, 7/8 arrived, each step announced about 1–4 s off.

## 2026-11-21: moved onto the UNO Q (the laptop connection was unreliable)
- The server now runs in a Docker container `route-guide` on the board (`--network host`, port 8080, `--restart unless-stopped`), next to the stair step tracker app, which is unchanged and still the startup app.
  - The broker is 127.0.0.1. The code is mounted from `~/route_guide/app`, the data from `~/route_guide/data`.
  - The image is python:3.13-slim + numpy + paho-mqtt, built on the board in about 1 minute.
- `deploy_guide.py` uses tools/deploy.py's `find_board` / `push` / `remote`. The laptop's route1 (8 walks + model) was copied over with `--push-data route1`.
- **Training on the board:** `train_policy.py` got a numpy backend (`NumpyMLP`: hand-written backprop + Adam).
  - `testing/check_numpy_grad.py`: loss, all gradients and one Adam step match PyTorch to about 3e-7.
  - route1 on the laptop: torch 64% / numpy 61% held-out follower accuracy (seed noise); numpy took 18 s, torch 37 s.
  - On the board: 139 s for 8 walks (8 folds + final), with the same numbers. The tracker kept about 30 ms/window with no new dropped rows. The container idles at 6% CPU and 25 MB.
- **Laptop option:** `laptop_train.py` downloads the walks (`/api/export`), trains with torch, and uploads (`POST /api/model`).
  - Download of all 8 walks: tested. Upload: tested by sending back the current model, so the board's model didn't change.
- The board server was checked over WiFi: status (board online, 8 walks, the model), and the pages load.
- **Not tested:** a reboot (the restart policy is the same as the broker's); walking with the phone against the board server.

## 2026-11-23: the board hosts its own WiFi; the guide runs on it
- `board_wifi.py`: NetworkManager hotspot "HudsonArduino-guide" (WPA2, 2.4 GHz ch 6, the board is 10.42.0.1, DHCP from NM's dnsmasq). Autoconnect priority 100, so it comes up at every boot. Password: `HOTSPOT_PASSWORD` in tools/board_secrets.py (gitignored).
  - One radio (ath10k): while hosting, the board is off Tufts_Robot and has no internet. `client` switches back.
  - Switches run as a detached script on the board (they drop ssh); a failed switch goes back to the previous mode.
  - tools/board_secrets.py HOSTS now tries 10.42.0.1 first.
- Dry run (`hotspot --test 60`): the AP came up at 10.42.0.1, the guide was listening on 8080, and the board rejoined Tufts_Robot by itself. The containers were unaffected.
- Then switched to hotspot mode for good (the board left Tufts_Robot as expected).
- **Not tested:** a phone on the hotspot (pages, speech), and a reboot in hotspot mode.

## 2026-11-23: fix: the guide crashed at every boot in hotspot mode
- After a reboot the hotspot came up fine, but `route-guide` crash-looped: `own_address()` (only used for the startup message) raised "Network is unreachable", because the hotspot has no default route, and then a name-resolution error. It had worked once only because the server was started on Tufts_Robot before the switch.
- Fix: `own_address()` never raises; on the board it finds the hotspot address via 10.42.0.2.
- `hotspot --test` now restarts the container while hosting (like a boot) and fetches /train. Result: running, 0 restarts, /train answers at 10.42.0.1. Then switched back to hotspot mode for good.

## 2026-11-23: fix: the guide jumped ahead partway down the 18-stair flight
- Hudson saw it on the stairs. The held-out tests showed it too: the old follower announced the landing / "down 6 stairs" 16–17 steps early (walks 2, 3).
- **Cause 1:** going down 18 stairs and going down 6 stairs look the same to the network; on the long flight it often said "down 6" (p = 0.8–0.97). Only the cumulative inputs differ, and those vary between walks.
- **Cause 2:** the follower let the belief run ahead. It could skip over a whole step during a pause at the top, and tiny floor belief in later steps grew every tick the network favoured them. Even when only one step ahead was allowed, the 2-step landing beat the 18-stair flight, because the net's leftover for it is divided by its small prior.
- **Fix (policy.py RouteFollower; no retraining, same model files):**
  - progress gate: leaving a walk / stairs step waits for GATE_START = 50% of its typical steps (or metres down / up), measured since the guide entered it;
  - the shown step is held below 50% unless the next step leads for 5 s;
  - skipping only over turns;
  - belief only from one step behind to one step ahead.
  - `RouteFollower(policy, gate=False)` is the old one.
- **Leave-one-walk-out on the laptop's 8 route1 walks** (old → new):
  - follower 60.8% → 65.4% of ticks right;
  - mean announcement error 2.23 → 1.71 s;
  - instructions >5 steps early: 12 → 4. None of the 4 are on the stairs; they are the left turn at the end of the 14-step walk, as before but smaller;
  - arrived 7/8 both, with 3 s of standing added at the end (the logs stop at the last tap).
  - The landing is now announced within 2 steps of reaching it, except walk 8, where it is 16 steps late (old: also 16).
- GATE_START 0.4–0.6 and hold 5–10 s all gave about the same numbers.
- **Not deployed yet:** the board was on its hotspot. Deploy from the laptop while it is on HudsonArduino-guide.

## Next
1. Hudson: join WiFi HudsonArduino-guide, use http://10.42.0.1:8080/train and /guide; continue DAgger walks (8/10 so far).

## Original test plan
1. `python -m pyflakes HW8/route_guide` (syntax and unused names).
2. `testing/sim_route.py` with a tracker model that has a climb head, then `train_policy.py --route sim --no-install`.
   - Check: the walks replay, the labels look right, the heading turns about +90 at left turns and about -90 at right turns.
   - Check the leave-one-walk-out guide accuracy and the numpy match.
3. `server.py`; open `/train` and `/guide` on the laptop browser first, then on the phone.
   - Check: the board chip, the route editor, start/next/stop with the real board (walk around the room), Train from the page, the guide.
4. Real route: walk 1 demonstration, Train, DAgger walks.
