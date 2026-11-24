# HW8 Route Guide: behavior cloning + DAgger on top of the stair step tracker

The route guide tells you where to go on **one route** it learned from you walking it, for example:
> Walk 12 steps → turn left → go down 16 stairs → turn right → walk 8 steps → arrived.

It uses the **stair step tracker** (`../stair_step_tracker`, unchanged: steps, metres up and down, climbing speed) plus the **raw IMU** (gyro → heading → turns).
- You train it with a phone page by walking the route **up to 10 times**. You correct it as you go (DAgger), then **behavior cloning** trains the model.
- A second, simpler phone page runs the model and only says where to go.

**Everything runs on the UNO Q**, including training and **its own WiFi network**: the phone joins the board's hotspot, so no outside WiFi is needed. The laptop is only needed to deploy, and optionally for faster training or a backup of the walks.

Design and decisions: [PLAN.md](PLAN.md). Log: [PROGRESS.md](PROGRESS.md).

## How it fits together
```
UNO Q
  App Lab app "stair-step-wearable" (unchanged)  --MQTT .../hw8/steps/state + raw-->  Mosquitto container (HW6)
  Docker container "route-guide" (this folder)   <--MQTT 127.0.0.1-----------------/
      server.py: features.py -> policy.py (BC network + RouteFollower), walk recording, numpy training
      port 8080, on the board's own WiFi "HudsonArduino-guide" (board_wifi.py; the board is 10.42.0.1)

phone, on the board's WiFi:  http://10.42.0.1:8080/train   route, walks, DAgger corrections, Train
                             http://10.42.0.1:8080/guide   "Turn left", "Walk 5 more steps", ...
laptop (optional): laptop_train.py  downloads walks, trains with PyTorch, uploads the model
```
- The container restarts by itself (`--restart unless-stopped`), so the guide is there whenever the board boots, next to the step tracker (the startup app).
- Walks and models live on the board in `~/route_guide/data`. They survive deploys and rebuilds.

## Files
| File | What |
|---|---|
| `server.py` | the web server: MQTT in, both phone pages, walk recording, DAgger, training, guiding; walk download / model upload for the laptop |
| `features.py` | `FeatureTracker`: steps / up / down since start, heading from the gyro, total turning, cadence, climb, turn rate. Also replays walk logs |
| `policy.py` | numpy behavior cloning network + `RouteFollower` (moves forward through the route steps, filters flicker) |
| `train_policy.py` | behavior cloning on all walks, leave-one-walk-out guide test, export. **numpy** backend (hand-written backprop, used on the board) or **torch** (laptop) |
| `route.py` | route format, checks, instruction text |
| `settings.py` | ports, paths, walk limit (10); board mode (`ROUTE_GUIDE_ON_BOARD=1`) vs laptop mode |
| `web/` | `train.html` + `train.js`, `guide.html`, `common.js`, `style.css` |
| `board_wifi.py` | switches the board between hosting its own WiFi (`hotspot`, the default after boot) and joining one (`client`, for internet) |
| `deploy_guide.py` | puts it on the board: copies the code (+ the tracker's `mqttlib.py`), builds the image, (re)starts the container |
| `docker/Dockerfile` | the image: python 3.13 + numpy + paho-mqtt (the code is mounted, not baked in) |
| `laptop_train.py` | optional: download walks from the board, train with PyTorch, upload the model |
| `testing/sim_route.py` | synthetic walks of a test route |
| `testing/check_numpy_grad.py` | the numpy backward pass + Adam vs PyTorch |
| `data/<route>/` | the laptop's copy (from before the move, and `laptop_train.py` downloads) |

## Using it
1. The stair step tracker runs on the board as its startup app, and the route guide container starts with the board.
2. On the phone, join the board's WiFi **HudsonArduino-guide** (the password is `HOTSPOT_PASSWORD` in `tools/board_secrets.py`; if the phone warns that it has no internet, stay connected). Then open **`http://10.42.0.1:8080/train`**:
   1. **Route:** type in the route in order (the count box, then + Walk steps / + Up stairs / + Down stairs / + Turn ...), then press **Save route**. Tap a step to change its count.
   2. **Walk 1, demonstration:** stand at the start and press **Start walk**. Walk the route. Tap **Next** each time you finish a route step (after the steps, after each turn, after the stairs, then "Done: arrived"). Then press **Stop and save**.
   3. **Train on all walks:** it trains on the board, in about 2–3 minutes for 8–10 walks. The log shows how well the guide did on walks it never saw.
   4. **Walk 2 and later, "Follow the model (DAgger)":** the phone shows (and says) the model's instruction, so follow it. Keep tapping Next at each real step end.
      - When the model is wrong, a red banner shows "Model: X / you: Y". Those taps are the correction.
      - Train again after each walk. Up to **10 walks**; delete a bad one with ×.
3. Open **`/guide`**, stand at the start, press **Start**, and follow it.

**Faster training on the laptop (optional):** `.venv/Scripts/python HW8/route_guide/laptop_train.py`. It downloads all walks into `data/route1/` (a backup), trains with PyTorch in about 40 s, and uploads the model; the board installs it at once.

## The board's WiFi
The board hosts its own network, **HudsonArduino-guide** (WPA2, the board is `10.42.0.1`), from every boot on. It has one WiFi radio, so while it hosts it is **not** on Tufts_Robot and has no internet. Walking doesn't need internet, but `--rebuild`, App Lab updates and the clock do.
```
python HW8/route_guide/board_wifi.py status            # which mode, plus the last switch log
python HW8/route_guide/board_wifi.py hotspot           # host the WiFi (stays on after reboots)
python HW8/route_guide/board_wifi.py hotspot --test 60 # host it for 60 s, then go back (a dry run)
python HW8/route_guide/board_wifi.py client            # join Tufts_Robot again (run with the laptop on the hotspot)
```
To deploy while it hosts, put the laptop on HudsonArduino-guide (deploy.py tries 10.42.0.1 first). A failed switch goes back to the mode it came from. If the board is ever unreachable, plug in USB (deploy.py uses adb first) and run `board_wifi.py client`.

## Deploying / maintenance (from the laptop)
```
python HW8/route_guide/deploy_guide.py                 # after changing the code: copy + restart
python HW8/route_guide/deploy_guide.py --logs          # the container's log
python HW8/route_guide/deploy_guide.py --rebuild       # rebuild the image (only for new packages)
python HW8/route_guide/deploy_guide.py --stop          # stop and remove the container
python HW8/route_guide/deploy_guide.py --push-data route1 [--force]   # copy laptop data to the board
python HW8/route_guide/deploy_guide.py --route route2  # open the guide on another route
```
The laptop version still works for testing (`.venv/Scripts/python HW8/route_guide/server.py`). It keeps its own data in `data/`, so don't record with both at once.

## Testing without walking
```
.venv/Scripts/python HW8/route_guide/testing/check_numpy_grad.py
.venv/Scripts/python HW8/route_guide/testing/sim_route.py --model <tracker model with a climb head>
.venv/Scripts/python HW8/route_guide/train_policy.py --route sim --no-install [--backend numpy]
```

## Limits
- One route, learned from your walks. The guide doesn't know where you are in the building; it only knows how far along the route you are.
- It needs the Start press at the real start. A wrong turn off the route isn't detected as "off route", although the model's confidence drops.
- The heading comes from an ankle gyro. It's good for "did I just turn left or right" and drifts slowly over minutes.
- Screen wake lock and some voice features need https on many phones. Over plain http, keep the screen on yourself.
