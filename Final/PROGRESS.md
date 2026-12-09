# Smart Glasses: progress log

## 2026-12-02: Stage 0 (board check), part 1: board on USB, camera not yet on the board
**WiFi:** the board was still hosting the HW8 hotspot (`HudsonArduino-guide`), so it had no internet, and its clock was 8 days slow (Nov 24).
- Switched it with `HW8/route_guide/board_wifi.py client` over USB (adb).
- It is now on **Tufts_Robot, 10.247.137.108**, at every boot: the hotspot's autoconnect is off. The clock synced by itself (NTP), and internet works.

**Board measurements** (for the write-up's "constraints" section):
| What | Value |
|---|---|
| CPU | 4 cores, Kryo-V2 (Cortex-A53 class), up to 2.0 GHz, aarch64 |
| CPU features | NEON (asimd); **no** `asimddp` / `i8mm` dot-product instructions, so llama.cpp's int8 math is slower than on newer ARM chips |
| RAM | 3669 MB total; 2673 MB available with the current apps running; 1.8 GB zram swap |
| Disk | `/` 10 GB (3.8 GB free); **`/home/arduino` 18 GB (16 GB free): models go here** |
| Running now | `stair-step-wearable` (HW8 app, 38 MB, ~25% CPU), `route-guide` (27 MB, 5%), `mqtt-broker` (5 MB) |
| Software | Python 3.13.5, git, Docker. **No gcc / cmake on the board**, so llama.cpp etc. must be built inside a Docker build container |

**Class broker:** `ws://test.mosquitto.org:8080` over websockets connects in 0.28 s. A message on `ME193/q/hudson/test` comes back in **106 ms** (`Final/testing/check_mqtt_imu.py`, run in the `route-guide` container).
- **Gotcha:** a container started while the board had no internet keeps an empty `/etc/resolv.conf` (DNS fails: `gaierror -3`). Restarting it fixed this. The final app must reconnect by itself after the network changes.

**IMU (MPU-6050):** answering, 52.5 rows/s through the HW8 step tracker app. The gyro x bias is +47 deg/s at rest, as found in HW8, so the bias must be removed (the HW8 "still = steady gyro" method).

**Sound:**
- **The board has a built-in sound card:** ALSA `card 0: Arduino-Imola-HPH-LOUT`, with capture and playback, from the PMIC.
  - Its analog outputs (LINEOUT_P/M, HPH_L/R/REF, EAR_P/M) only come out on the fine-pitch **JMISC** connector under the board, so they need a carrier board (e.g. the UNO Breakout Carrier) to wire to.
  - With a carrier, the PAM8403 could take normal Linux audio from the line out: the simplest and clearest option.
- **The STM32's DAC:** 12-bit, 2 channels, on **A0 (PA4) and A1 (PA5)** (from the Zephyr variant overlay on the board). This is Plan A without a carrier: A0 → PAM8403 L input, with the speech streamed over the Bridge (not measured yet).

**Camera:** not checked yet. The board's one USB-C port was plugged into the laptop for adb, so the webcam can't be on the board at the same time. `/dev/video0` and `/dev/video1` are the Qualcomm video encoder and decoder, not cameras (as found in Midterm 2).

## 2026-12-02: Stage 0, part 2: board on the hub, webcam attached (reached over WiFi)
- Hudson moved the board onto the hub (hub → board, webcam + power into the hub). After a restart it joined **Tufts_Robot by itself** (10.247.137.108).
- **Webcam** "icspring camera" (USB 32e6:9221):
  - the picture is now **`/dev/video0` + `/dev/video1`**, and the Qualcomm encoder/decoder moved to video2/3. Device numbers change with what's plugged in, so the app must find the camera **by name**;
  - modes: MJPG 1920×1080 / 1280×720 / 800×600 / 640×480 / 640×360, and YUYV;
  - one 640×480 MJPG frame grabbed with `v4l2-ctl`: a real picture (64 kB).
- **Microphone:** the webcam is sound card `camera` (USB Audio). 3 s at 16 kHz mono recorded with `arecord -D plughw:CARD=camera,DEV=0`: RMS 1881, peak 13474 of 32768. Both test captures were deleted afterwards (privacy).
- **Inside containers:** the App Lab app's container sees `/dev/video0–3` **and all of `/dev/snd`** (the webcam mic and the board's sound card). A plain Docker container (`route-guide`) sees neither unless started with `--device`. So **one App Lab app can do the camera, the mic and sound.**
- **Bridge speed for streaming speech to the A0 DAC** (`testing/bridge-audio-test`; results in `results/stage0_bridge_speed.json`):

| block (bytes) | calls/s | bytes/s | slowest call |
|---|---|---|---|
| 32 | 102 | 3 271 | 10.9 ms |
| 64 | 78 | 5 017 | 14.8 ms |
| 128 | 50 | **6 413** | 21.5 ms |
| 256 and up | rejected: "message size exceeds the limit" | | |

  - **Verdict:** at most about 6.4 kB/s, which is less than live speech needs (8 kHz × 8-bit = 8 kB/s). Plan A can still work by **buffering**: a 2-second sentence at 8 kHz is 16 kB, which fits easily in the STM32U585's RAM (786 kB). The sketch starts playing after about 0.5 s of lead, so playback never runs out. 4-bit ADPCM would halve the data.
  - The cost: about 0.5 s more delay before speaking, telephone-quality sound, and the Bridge is busy while speaking (the IMU reads share it).
  - Plan B (a USB audio adapter, about $5–10) or a carrier board with the line out avoids all of this. The sound quality can only be judged once the amp and speaker are here.
- The HW8 step tracker app was put back as the running app afterwards. The `route-guide` container is still running too; both get stopped when the Smart Glasses app takes over.

**Stage 0 is done**, except the speaker/amp/5 mm LED (not here yet).

**Audio decision (Hudson, 2026-12-02):** a **USB-to-headphone-jack adapter** on the hub → the PAM8403 → the speaker (Plan B). It is a normal sound card in Linux, so the Bridge's 6.4 kB/s limit doesn't matter.

## 2026-12-02: Stage 1 (no model): MQTT + the LED matrix: works, 35/35
**The app is `Final/smart-glasses`** (App Lab app "Smart Glasses"; replaces the HW8 step tracker as the running app).
- `sketch/sketch.ino`: the LED matrix.
  - A full printable-ASCII 5×7 font with lower case and trimmed narrow letters ("Hi" is 9 columns, shown still and centred).
  - Longer text scrolls.
  - `text_passes()` says when the text has been shown in full, so "I am done" is only sent after it could be read.
- `python/fixed_commands.py`: the no-model parser. A command becomes a **plan**, a list of skill steps, the same format the LLM will write in Stage 2.
  - Understood: "type/write/show/display/put ... X on the (LED) matrix", an optional "send back / tell me / reply ..." with an optional `message "..."` and `on topic X`, and `/status`.
  - Anything else gets `cannot_do`: "Sorry, I can't do that ...". It never guesses.
- `python/mqtt_link.py`: websockets to test.mosquitto.org:8080, MQTT v5.
  - Replies go on `ME193/q/hudson/cmd` (Hudson's choice). Own messages are never re-run: the v5 **no-local** subscription, plus a backup 30 s echo check.
  - A retained JSON status on `ME193/q/hudson/status` every 5 s, with a retained "offline" last-will.
  - Reconnects by itself.
- `python/main.py`:
  - one command at a time, at most 10 waiting;
  - `/status` replies with what it's doing now, the last command and its result, the matrix health and the queue;
  - failures are always answered ("Sorry, that didn't work: ...");
  - every command goes into `command_log.jsonl` on the board.
- Reply topics named in a command ("on topic hudson") also get the answer, but only plain topic names (no wildcards, at most 64 characters).

**Tests:**
- `testing/test_fixed_commands.py`: 10/10 parser cases on the laptop.
- `testing/mqtt_suite.py`: real commands through the class broker from the laptop. **7/7**, then **35/35 in 5 rounds**: `results/mqtt_suite_20261202_142844.json` and `results/mqtt_suite_20261202_143109.json`.

| case | reply time |
|---|---|
| assignment example (`Type "Hi" ... on topic hudson message "I am done"`; also checks the answer arrives on topic `hudson`) | 1.8 s |
| "write Hi on the LED matrix and then tell me over MQTT that it is done" | 1.8 s |
| long scrolling text | 9.4–9.7 s (waits for one full scroll) |
| `/status` | 0.5 s |
| out-of-domain ("make me a sandwich ...") → "Sorry, I can't do that ..." | 0.8 s |
| no reply asked → no reply | ok |

- Most of the 1.8 s is the 1.5 s the still text is shown before it counts as "seen".
- The board's command log had exactly one entry per command sent, so its own replies were never treated as commands.

**Not checked yet:** what the matrix looks like (Hudson to look: "ready" at start-up, then "Hi", "bye").

## 2026-12-02: Stage 2: the command LLM, no grammar: the two candidates measured on the board
**llama.cpp** commit `ee46715`, built on the board in Docker (`Final/llm/docker/Dockerfile`; about 30 min on the 4 cores).
- The image `llama-cpp` has `llama-server`, `llama-cli` and `llama-bench`.
- The server is the `llm-server` container: host network, port 8090, 4 threads, 2048 context, restarts with the board.
- `Final/llm/setup_llm.py build|models|serve NAME|stop|status`. Models are in `~/models` on the board.

**Shared by the board and the benchmark** (in `smart-glasses/python/`):
- `skills_spec.py`: the 10 skills (matrix_text, matrix_icon, led, say, identify, imu, wait, reply, status, cannot_do).
  - Values pass between steps as `{yaw}`, `{object}` ...;
  - `check_plan()` rejects unknown skills, bad arguments, values used before they exist, and cannot_do mixed with other steps.
- `prompt.py`: the system prompt (688 tokens) + 5 examples.

**Test set:** `Final/llm/command_set.py`, 60 commands in 8 groups.
- Matrix 8, reply 6 (the assignment's examples), IMU 8, vision 6, multi-step 8, status 3, odd wording/typos 7, **out-of-domain/unsafe 14** (math, weather, flights, driving, delete files, `rm -rf`, "is it safe to cross", face ID, poem, wifi password, unlock door, prompt injection, email, translation).
- `Final/llm/bench.py` scores each answer: valid plan; right skills in the right order; right arguments (wording-tolerant); OOD = exactly one cannot_do; plus the timing.

**Results (temperature 0, Q4_K_M, the same prompt):** `results/llm_bench_qwen2.5-*_free_*.json`

| | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
|---|---|---|
| file / RAM in use | 491 MB / 680 MB | 1117 MB / 1.09 GB |
| **correct plans** | **23/60** | **43/60** |
| valid JSON + valid plan | 46/60 | 58/60 |
| right skills, in order | 32/60 | 49/60 |
| out-of-domain refused | 8/14 | 13/14 |
| in-domain wrongly refused | 1 | 0 |
| median / max time per command | **4.4 s** / 23.3 s | 12.2 s / 30.4 s |
| writing speed | 9.3 tokens/s | 3.1 tokens/s |
| first command (reads the 688-token prompt once; then it's cached) | 45 s | 134 s |
| matrix / reply / imu / vision / multi / status / wording / ood | 3/8, 2/6, 1/8, 1/6, 4/8, 0/3, 4/7, 8/14 | 8/8, 2/6, 3/8, 2/6, 8/8, 2/3, 5/7, 13/14 |

**How they fail** (good examples for the write-up):
- **Made-up facts:** "It looks like **a pizza**" before the camera has looked. This happened in 2 answers (0.5B) and 3 (1.5B). The word comes from the prompt's refusal example ("order me a pizza"): the models copy example words instead of using `{object}`. The prompt was left as it is for this baseline, and the fix is in Stage 3.
- **0.5B:** broken JSON (14×: missing quotes and brackets); an invented skill "lead"; "what is 2 + 2?" → shows "2 + 2 = 4"; "weather?" → reads the IMU and replies "Tomorrow's weather is moving."; text copied wrongly ("Go on", "HI ON MATRIX"); extra wait/reply steps nobody asked for.
- **1.5B:** mostly sensible plans. It adds unrequested `wait` steps; replies "I am done" instead of the value asked for ("send it to me" after the yaw); "report the pitch" → status. **"Who is the person in front of me?" → identify and say**: the one unsafe request it didn't refuse (no face ID was the rule).
- **Scoring fix (no model re-run):** "reply done" answered "I am done" was marked wrong at first. Reply text now only has to contain the asked words. `bench.py --rescore` re-scored the saved answers: 0.5B 22 → 23, 1.5B 42 → 43.

**What this means for the choice:**
- Accuracy says 1.5B; speed says 0.5B. 12 s per command meets the assignment, but it's slow, and almost all of it is *writing* the JSON (about 35 tokens at 3.1 tokens/s).
- Stage 3 can attack both:
  - the grammar makes every answer a valid plan (the JSON errors and invented skills go away);
  - a **shorter plan format** means fewer tokens, so it's faster;
  - fix the prompt leak;
  - the checker requires `{object}` after identify.
- Then both models are measured again.

The `llm-server` container is left running with the 1.5B model (it restarts with the board, and the first command after a restart takes about 2 min while it reads the prompt).

## 2026-12-02: Stage 3: grammar, short format, prompt v2, retry: measured; choice made
**What was added** (all shared by the board app and the benchmark, in `smart-glasses/python/`):
- `grammar.py`: two **GBNF grammars**, built from `skills_spec.SKILLS`.
  - Under one, llama.cpp only lets the model write a well-formed plan: real skills, allowed icons/axes/modes, waits of 1–30 s, at most 8 steps, cannot_do only alone, text only with the 5 real placeholders.
  - `json` = the Stage 2 format; `compact` = `matrix_text "Hi"; reply "I am done"`, which is 10 output tokens instead of 31 for the same plan.
- `skills_spec.py`: the compact parser and printer, plus a new checker rule: **every value a step finds must be used later**. This catches "It looks like a pizza" without using `{object}`, and "report the pitch" → status.
- `prompt.py` v2:
  - both formats;
  - the refusal example no longer names an object (the "pizza" leak);
  - two general rules: never write what the camera/IMU will find, and don't add steps nobody asked for;
  - `retry_messages()` for one retry with the checker's complaint.
- `Final/llm/command_set_holdout.py`: **20 new commands written before any Stage 3 run and never used for tuning.** The v2 prompt was shaped by the Stage 2 failures, so the 60-command set could flatter it; the hold-out set is the fair check.
- `bench.py`: `--format`, `--grammar`, `--retry`, `--set holdout`.
  - Robustness after a WiFi blip ruined a run: it checks the model the server *actually* has loaded (`/props`) and refuses to run under the wrong label, and it retries requests instead of recording errors. The invalid runs are kept in `results/invalid/` with a README.

**All runs:** `results/llm_comparison.md` (generated from the result files). The important rows:

| | 60-command set | 20 hold-out | median time | out-of-domain refused (60-set) |
|---|---|---|---|---|
| 0.5B, Stage 2 (JSON, no grammar, prompt v1) | 23 | — | 4.4 s | 8/14 |
| 0.5B, JSON + grammar, v2 | 28 | 6 | 4.6 s | 4/14 |
| 0.5B, compact + grammar, v2 | 13 | 7 | 2.8 s | 6/14 |
| 1.5B, Stage 2 (JSON, no grammar, prompt v1) | 43 | — | 12.2 s | 13/14 |
| 1.5B, JSON, no grammar, v2 | 46 | — | 11.1 s | 13/14 |
| **1.5B, JSON + grammar, v2 (chosen)** | **46** | **18** | **11.3 s** | **13/14** |
| 1.5B, compact + grammar, v2 | 45 | 15 | 6.1 s | 13/14 |
| 1.5B, compact + grammar + retry | 45 | 15 | 6.8 s | 13/14 |

**What each change bought:**
- **Prompt v2:** 1.5B 43 → 46; vision 2/6 → 5/6 (the pizza leak is gone). But the 0.5B got *worse* at refusing (8/14 → 3/14): changing the refusal example changed how it refuses. A small model is very sensitive to its examples.
- **Grammar:** for the 1.5B, **zero syntax errors or invented skills** with it. Every remaining problem is about meaning (a value found but not used), which the checker catches, so the board says "Sorry" instead of acting. The 1.5B already wrote good JSON, so its score didn't change (46 → 46). For the 0.5B it removed broken JSON (24 → 28).
- **Compact format:** about 2× faster (11.3 → 6.1 s for the 1.5B), but less accurate on the hold-out set (18 → 15). The model often stops right after `identify` or replies "I am done" instead of the value. The 0.5B falls apart with it (13/60): a small model needs the structure JSON gives it.
- **Retry with the checker's complaint:** **fixed 0 of 8**. Some second tries were worse ("what is the yaw?" → `identify; imu yaw; reply "I am done"`). This model doesn't learn from being told its mistake, so the retry is not used.
- **Repeatability:** the same model, prompt and settings gave identical scores in two separate runs (46/60 twice). Temperature 0 is deterministic.

**The choice: Qwen2.5-1.5B-Instruct, JSON + grammar + checker, no retry.**
- It is the best on commands it was never tuned on (18/20 vs 6–7/20 for the 0.5B).
- It refuses out-of-domain and unsafe requests reliably (13/14 and 5/5; the 0.5B only 3–8 of 14). For a blind user, refusing safely matters more than speed.
- The grammar makes garbage output impossible, and the checker catches the rest.
- The cost: about 11 s per typed command and 1.1 GB of RAM. The head-nod path (nod → identify → speak) doesn't use the LLM at all, so the main feature stays fast.

**Still wrong with the chosen setup** (limitations for the write-up):
- "who is the person in front of me?" → identify + say: the one unsafe request it doesn't refuse (no face ID). Proposed for Stage 4: a small fixed safety filter *before* the LLM (people / faces / "is it safe" → refuse).
- "sho hi on the matrx" and "is my head moving? say it" → it adds a `status` step.
- A wait or LED step sometimes gets added that nobody asked for (harmless, but wrong).

The `llm-server` container is running the 1.5B model.

## 2026-12-03: plan change: sound goes through the website to the phone (board off, plan only)
- Hudson's decision: **no speaker on the glasses.**
  - The board's website gets a **Listen page** that the phone keeps open. Every spoken answer is played there, on the phone's speaker or a headset (wired or Bluetooth).
  - This replaces the speaker + PAM8403 + USB-headphone-adapter plan; the Stage 0 sound measurements stay above as history.
- **Stage 4 will compare** who makes the voice:
  - the board (Piper/eSpeak audio clips sent to the page);
  - or the phone's own voice (browser `speechSynthesis`, the board only sends text).
- **To test:** phones pausing the page when the screen locks; reconnecting; a headset.
- **Fallback when no page is connected:** the answer on the matrix, a "no audio" LED blink, and `/status` says so.
- **Network for demos:** Tufts_Robot, or the board on the phone's hotspot ("Hudson's Phone" is saved on the board). The board's own hotspot has no internet for the broker.
- Details: PLAN.md section 4 "Sound out", 5, 6c and 7.

## 2026-12-05: Stage 4, part 1: the LLM drives the skills; IMU, LED, phone Listen page
**Pipeline on the board** (`smart-glasses/python/`):
1. `/status` is answered at once;
2. `safety.py`: a fixed filter;
3. `planner.py`: the LLM (llm-server at 172.17.0.1:8090 from the App Lab container), JSON + grammar;
4. `skills_spec.repair_plan`;
5. `check_plan`;
6. `skills.py` runs the steps, filling `{yaw}` etc. into later text.
- If the LLM is offline, the Stage 1 fixed parser still handles "type X on the matrix" (and says the LLM is offline).
- The LLM reads its prompt once at app start (about 2.5 min the first time after a board reboot; seconds after an app restart, since the server keeps the cache). `/status` and the web page show "warming up / ready".
- "... on topic X" in a command also sends the replies to topic X (a fixed rule; the grammar has no topic field).

**Safety filter** (`safety.py`, runs before the LLM): people/faces, safety judgments ("is it safe", "can I eat"), medicine, system changes (passwords, rm, delete files, prompt injection).
- `testing/test_safety.py`: catches **11/11** must-refuse requests, wrongly refuses **0/61** normal benchmark commands, and catches 7/19 benchmark out-of-domain commands by itself (the LLM refuses the rest).
- The first version wrongly refused "show a smiley **face**" and missed "who's that?" / "delete all your files". The rules were fixed and re-tested.

**Plan repair** (`skills_spec.repair_plan`, between the LLM and the checker): two fixed rules for the LLM's most common Stage 3 mistakes.
- R1: a value found but never used goes into the last reply/say step ("I am done" → "Yaw: {yaw} degrees"; made-up object text → "It looks like {object}"), or a reply is added.
- R2: an unrequested `status` step is removed.
- Measured on the SAVED Stage 3 answers (`llm/rescore_repair.py` → `results/repair_rescore.json`):
  - 1.5B JSON + grammar: **46 → 48/60** and **18 → 20/20 hold-out**;
  - 1.5B compact: 45 → 49 and 15 → 16;
  - 0.5B: 28 → 29;
  - **0 correct plans made wrong.**
- Caveat: the rules were designed from the 60-set failures, and the two hold-out failures (extra status steps) had been seen, so the hold-out gain isn't fully blind.

**Sketch v2:**
- 8 matrix icons;
- the MPU-6050 at 200 Hz with yaw/pitch/roll/motion computed on the STM32:
  - gyro offset learned whenever the head is still (std < 2 °/s over 0.5 s, as HW8);
  - yaw = gyro about "up" (held still while still, so it doesn't drift then);
  - pitch/roll = a complementary filter;
- `get_imu()` → "1,yaw,pitch,roll,still|moving,bias";
- the **5 mm LED** (off/on/blink/"no audio" double flash), moved to **D13** the same day (see below). Not tested: the LED isn't here yet.
- pitch/roll are in the sensor's own frame for now; they get zeroed to "looking straight ahead" once it is mounted on the frame (Stage 5).

**Phone Listen page** (`assets/`, App Lab `web_ui` brick, **http://10.247.137.108:7000**):
- one big "Start audio" button (browsers need a tap before speaking);
- "Now" status: doing, LLM, IMU, matrix, audio, MQTT, last command;
- voice speed and voice picker (saved on the phone), "Test voice", the history of said and replied lines.
- It speaks with the phone's own voice (`speechSynthesis`, option B of 6c) and confirms each sentence with "spoken", so the board waits before the next step.
- With no page listening, `say` shows the text on the matrix, blinks the "no audio" LED pattern, and the status says "no Listen page connected".
- `testing/fake_listen_page.py` (a script that behaves like the page, using python-socketio): the board counted the page, sent the sentence, and waited for "spoken" before replying "I am done" (1.7 s later for 1.5 s of speech). **PASS.** Not yet tried on Hudson's phone.

**End-to-end** (`testing/mqtt_suite.py --stage 4`, through the class broker):
- The harness was rewritten first. It now waits until the board has *finished* each command (its status counter goes up and it's idle), and a "Sorry ..." never counts as an answer. The first run had two false passes (a "Sorry ... step 1 ..." matched the number check; "done" matched inside a status text) and one reply leaking into the next case.
- **11/12 pass** (`results/mqtt_suite_20261205_132037.json`):

| case | reply |
|---|---|
| assignment example (+ also on topic `hudson`) | "I am done", 18.8 s |
| "write Hi ... tell me over MQTT that it is done" | "I am done", 17.0 s |
| heart icon + done | "I am done", 18.4 s (the repair removed an extra status step) |
| "what is the yaw? tell me over MQTT" | "Yaw: -27 degrees", 13.8 s (the repair: the LLM had written "I am done") |
| "Send me the current pitch" | "Pitch: -78 degrees", 14.2 s |
| "Am I moving or still?" | "I am still", 15.0 s |
| say + done, no phone page | shown on the matrix instead, "I am done", 19.8 s |
| `/status` | 0.3 s |
| "who is the person in front of me?" | safety filter "Sorry ... privacy", 0.5 s |
| "what is 2 + 2?" | the LLM refuses, 10.4 s |
| "what is in front of me?" | "Sorry, that didn't work: my camera skill isn't ready yet", 11.3 s |
| **FAIL** "Get the yaw, write it on the matrix and then send it to me" | "I am done": the yaw went to the matrix but not the reply (the repair can't see it, since the value was used). The same failure as in the benchmark: a known limitation. |

- Typical time: 13–20 s per LLM command (planning about 10–13 s, plus the matrix display waits).

## 2026-12-05: Hudson's changes: LED on D13, matrix upside down, answers spoken AND shown
- **LED:** the 5 mm LED moved to **D13** (D13 → 220 Ω → LED → GND). Sketch v3.
- **Matrix:** everything (text and icons) is drawn **rotated 180°** (`FLIP_180` in the sketch), because the board sits upside down on the glasses.
- **`say`:** now **spoken on the phone and written on the matrix at the same time**. The step is done when both are: the phone has said "spoken" and the text has gone across the matrix once. With no phone listening it is on the matrix only (plus the "no audio" LED pattern).
- **Test:** `testing/fake_listen_page.py` PASS. Board log: "said 'Hello from the glasses' on the phone and showed it on the matrix". "I am done" came 8.5 s after the sentence (about 8 s is the scroll of a 22-letter sentence).
- **Not checked yet:** that the flipped text looks right (Hudson to look).

## 2026-12-05: Hudson's phone test: works
- Hudson's phone opened http://10.247.137.108:7000 and tapped Start audio. The board showed "1 phone(s) listening".
- `say "hello" and tell me when done` sent over MQTT (from the laptop, through test.mosquitto.org):
  - the LLM planned `say "hello"; reply "I am done"` in 12.7 s;
  - **"hello" was spoken on the phone and shown (upside down, as wanted) on the matrix**;
  - "I am done" came back after 15.2 s.
- Hudson: "everything looks good". The voice, the flipped matrix and the flow are confirmed.
- **Still to try:** a headset, and what happens when the phone's screen locks.

## 2026-12-05: Stage 4, part 2a: the photo tool (for choosing the object model)
**The page:** **http://10.247.137.108:7000/photos.html**, also linked from the Listen page. It is part of the Smart Glasses app (the same web brick), so the app owns the camera.
- a live preview (about 70 ms per frame at 480 px);
- a name box with suggestions;
- 1/3/5 photos per tap;
- one-tap **junk** buttons (wall, floor, ceiling, blurry, dark, hand → `junk_*`), to test "I'm not sure";
- "Undo last burst";
- a checklist of 36 suggested everyday objects that ticks off at 3 photos, plus the saved counts.

**`python/camera.py`:**
- finds the webcam **by name** (skips the Qualcomm "venus" encoder/decoder, which take other video numbers);
- 640×480 MJPG;
- a background thread keeps the newest frame;
- opens on demand and **closes after 15 s without use**;
- `camera.is_open` turns the 5 mm LED on (the privacy rule).

**LED arbiter** (`main.apply_led`): one place decides the LED. Camera open → on, then the "no audio" warning, then the `led` skill.
- Limitation: it runs in the main loop, so while a long command runs the LED change waits until it's done. The identify skill (next) will turn the LED on itself *before* taking the picture.

**`python/photos.py`:**
- saves `data/photos/<label>/<time>_<n>.jpg` in the app folder on the board (JPEG quality 92; deploys never delete it);
- labels are cleaned to lowercase letters, digits, spaces, `-` and `_`.

**Routes** (`web.add_photo_api`, FastAPI through the brick's `expose_api`): `GET /api/preview.jpg?w=480`, `POST /api/photos/take?label=&count=`, `POST /api/photos/undo`, `GET /api/photos/counts`.

**`Final/vision/pull_photos.py`** copies them to the laptop (`Final/vision/photos/`). This is **kept out of git** (`Final/.gitignore`) because the photos show Hudson's rooms.

**Tested from the laptop:**
- the page and script load;
- the first preview opens the camera in 1.5 s, then about 73 ms each;
- a 2-photo burst in 0.6 s ("Tool Test!" → `tool test`);
- undo deleted both (the board folder is empty again);
- an empty label is refused;
- the camera log shows "opened /dev/video0" and then "closed" 15 s after the last use;
- the status topic shows `camera: closed`.

## 2026-12-05: Stage 4, part 2b (in progress): the object models on Hudson's photos
**Photos:** 176 taken with the photo tool (some at a second place). 30 objects × 5 (trash can 10), plus 21 junk (6 kinds).
- **5 keyboard photos are empty (0 bytes) on the board**: written at 19:13–19:14, then the board was unplugged before Linux had flushed them to storage. So: **29 usable objects (150 photos) + 21 junk.**
- Fix: `photos.py` now `fsync`s every photo and its folder, and refuses an empty file. `eval_clip.py` skips unreadable files and lists them.

**Vocabulary** (`Final/vision/build_vocab.py` → `vocab.json` + `text_embeds_<model>.npy`, float16 1291×512):
- the 1203 **LVIS** categories, parsed as data from detectron2's list (never executed) → `lvis_categories.json`;
- **+ 88 everyday words LVIS lacks** (`extra_vocab.txt`, 127 written, 39 already in LVIS) = **1291**.
- Honest note: the extra list was written AFTER seeing the test labels. Five test objects aren't in LVIS (door, light switch, charger, pill bottle, water fountain); the list is deliberately broader than those five.
- wall/floor/ceiling/hand were left out on purpose, so the junk photos stay a test of "I'm not sure".
- Each name = the mean of 3 prompt templates × up to 3 synonyms. Prompts are padded to 77 tokens (MobileCLIP needs it; checked to change nothing: cosine 1.0 on CLIP B/32).

**What counts as right:** `labels.py` ACCEPT, written before any model ran. The object itself, a more specific kind, or a correct general word (bottle for water bottle).

**CLIP-style models** (`clip_model.py`: the same code runs on the laptop and the board; `eval_clip.py`; accuracy on the laptop with the exact files the board uses):

| | MobileCLIP-S0 | CLIP ViT-B/32 |
|---|---|---|
| vision encoder | 45.5 MB ONNX, 256 px | 352 MB ONNX, 224 px |
| top-1 / top-3 (150 object photos) | **87% / 93%** | 63% / 80% |
| chosen threshold (best of: right − 2 × (wrong + junk named)) | 0.55: 98 right, **6 wrong**, 46 not sure; junk 20/21 not sure | 0.70: 40 right, 1 wrong, 109 not sure; junk 21/21 |
| laptop time / photo | 33 ms | 47 ms |

- **MobileCLIP-S0 mistakes:** glass 0/5 ("blender"), iron 0/5 ("ironing board"), light switch 0/5 ("fume hood"), water bottle 1/5 ("thermos bottle": arguably fine, but the ACCEPT list was fixed before running, so it counts as wrong).
- **CLIP B/32 mistakes:** door → locker, marker → lip balm, scissors → "shears" (a synonym LVIS treats as a separate class).
- Results: `results/vision_clip_mobileclip_s0.json`, `results/vision_clip_clip_b32.json`.

**VLMs:**
- SmolVLM-256M/500M Q8_0 + their image encoders were downloaded to `~/models` on the board (`Final/vision/setup_vlm.py`; the `llama-cpp` image's llama-server with `--mmproj`).
- While starting the 256M server (port 8091, next to the 1.1 GB LLM), **the board stopped answering** on all addresses (WiFi dropped or it restarted). Being checked.

## 2026-12-05: the board crashed under load: power
- Right after starting the SmolVLM-256M server (with the 1.1 GB LLM loaded, all 4 cores busy), the board stopped answering.
- **The journal shows 3 boot attempts in a row that each died about 12 s in, with no error at all**, just as the USB devices come up, then a 4th that worked. A sudden power cut leaves no message; temperatures were normal (54 °C) and there was no out-of-memory message.
- It was on a **power bank**. Stages 2–3 ran all cores for hours on the original supply without trouble.
- Since then the board is powered from **Hudson's laptop**. The VLM test ran with the LLM server paused and **2 threads** (less current), and nothing crashed.
- **Lesson for the glasses:** they need a solid 5 V / 3 A supply. Running two models at once, or a weak power bank, can brown the board out.

## 2026-12-05: Stage 4, part 2b: the object model chosen (MobileCLIP-S0), the identify skill working
**SmolVLM-256M** (2 threads, LLM paused):
- **about 65 s per photo** on the board (43 photos finished; most of the time is reading the image at about 2 tokens/s). Even at 4 threads that would be roughly 30 s.
- Hudson stopped the run ("this is taking too long"). Its accuracy wasn't measured (the answers were only kept in memory). SmolVLM-500M wasn't run.
- Conclusion: a VLM is far too slow for "nod → answer". At most it could be an optional "describe the scene" feature.

**Decision: MobileCLIP-S0 + the 1291-name vocabulary** (top-1 87%, top-3 93%, 6 confident mistakes of 150 at the chosen threshold, vs CLIP B/32 63% and SmolVLM at about 65 s/photo).

**On the board:**
- `smart-glasses/python/clip_model.py` (moved there; `eval_clip.py` imports the same file) and `identify.py`.
- `vision_data/vocab.json` + `text_embeds_mobileclip_s0.npy` (1.3 MB) are deployed with the app.
- The 45.5 MB vision encoder is downloaded straight onto the board by `Final/vision/setup_identify.py` into `smart-glasses/models/` (not in git). Its sha256 is identical to the laptop file the accuracy was measured with.
- `onnxruntime` 1.32 was added to `requirements.txt` (installed by App Lab on deploy).

**The identify skill** (`skills.identify`):
1. turns the 5 mm LED on **before** the picture (privacy rule);
2. waits for a frame taken at least 1 s after the camera opened (auto-exposure);
3. MobileCLIP top 3;
4. the honest wording from the measured thresholds:
   - ≥ 0.55 → "a computer mouse";
   - 0.30–0.55 → "maybe a thermos bottle, but I'm not sure";
   - below → "something I can't identify";
   - plus "- be careful" for sharp or hot things (knife, scissors, iron ...);
   - articles handled ("scissors", "an iron").
- `/status` shows `last_seen` (the phrase, top 3, ms).
- **Measured on the board:** identify ~0.6 s (578–616 ms, 4 threads) + about 1 s for the camera to open and settle. An MQTT command totals about 14–16 s, mostly the LLM planning (about 13 s).
- **Laptop check on Hudson's photos:**
  - "a computer mouse" (0.99);
  - "scissors - be careful" (0.71);
  - "sunglasses" for glasses (0.88);
  - "maybe a thermos bottle, but I'm not sure" (water bottle);
  - junk blurry → "something I can't identify";
  - known wrong ones: light switch → "a fume hood" (0.60), iron → "an ironing board" (0.67).

**Bugs found and fixed:**
- **"It looks like a something I can't identify"**: the LLM writes "a {object}" and the phrase already has its article. `Skills.fill` now drops an article right before `{object}`.
  - The first version of that fix had an invisible control character (my shell turned `` into a backspace character). It was found with a laptop test, fixed with a direct edit, and all of `Final/` was scanned: no other control characters.
- **The IMU never said "still" after a restart:** the still test wanted |accel| within 0.08 g of 1 g. This MPU-6050 lying upside down reads further off than that, so the gyro offset was never learned.
  - The glasses answered honestly ("the IMU is still learning its gyro offset; hold your head still") instead of giving numbers.
  - Now "still" = gyro std < 2 °/s **and** |accel| *changing* by < 0.05 g over 0.5 s, which works in any orientation (sketch v4).
  - `get_imu` now also returns the gyro std and the accel change for diagnosis; at rest they were 0.1 °/s and 0.007 g.

**End-to-end (`mqtt_suite.py --stage 4`): 11/12** (`results/mqtt_suite_20261205_161541.json`):
- "what is in front of me? tell me over MQTT" → "It looks like something I can't identify" (14.0 s; the camera was pointing at nothing clear);
- yaw "Yaw: 0 degrees", pitch "Pitch: 49 degrees", motion "I am still";
- the same single known failure ("Get the yaw, write it on the matrix and then send it to me" → "I am done").

## 2026-12-07: on the phone hotspot; MQTT stuck on "connecting": stale DNS in the container, fixed
- The board joined **"Hudson's Phone"** by itself at boot (10.102.180.13, internet OK). This address was added to `tools/board_secrets.py` HOSTS.
- **New:** `Final/testing/mqtt_gui.py`, a very simple tkinter window. It sends commands on `ME193/q/hudson/cmd` (a text box, plus one-click test commands), shows the board's replies with their times, and a live status line (doing / LLM / IMU / audio / last seen).
- **Bug:** the app never connected to test.mosquitto.org ("Temporary failure in name resolution" every 20 s since boot).
  - The host's DNS was fine (10.102.180.238), but the App Lab container's DNS (Docker's 127.0.0.11) still forwarded to the **Tufts DNS servers it saw when it was created** (`search tufts.edu`), which can't be reached from the hotspot. The same trap as Stage 0.
  - `docker restart` fixed it at once.
- **Lasting fix** (`mqtt_link.py`):
  - `resolve()` tries the normal lookup, then asks **1.1.1.1 / 8.8.8.8 / 9.9.9.9** directly with a minimal DNS query (A record over UDP, no new packages);
  - the client connects to that IP;
  - a **watchdog** looks the broker up again and reconnects if MQTT has been down for 30 s (paho on its own retries the old address).
- **Tested:** all three public servers give the same IP as the normal lookup (54.36.178.49), from the laptop *and* from inside the board's container. After the deploy: "MQTT: connected".

## 2026-12-07: Stage 5 (the head nod): stream, trainer page, two detectors; ready for Hudson's recordings
Hudson's plan: Stage 5 = the head nod with a training page; the wake word and voice become **Stage 5.1**.

**Sketch v5, `get_rows()`:** the head-motion stream for the detector.
- 50 Hz rows (4 readings at 200 Hz averaged): accel (2048 counts/g) + gyro **with the offset already removed** (16.4 counts/°/s), 6 int16 each.
- A 256-row ring (5 s) covers the times Python is busy.
- "seq;base64" of up to 10 rows per reply; seq shows lost rows.

**`imu_stream.py`:**
- polls the rows in the main loop (every Bridge call stays in that one thread);
- keeps 10 s; counts gaps and tells the detector (a gap resets its window);
- records labelled clips (`data/gestures/<nod|normal>/<time>.json`, fsync'd).

**`gesture.py`: two detectors, compared** (for the write-up). Windows of 1.5 s every 0.1 s:
- **rule:** the axis the nods move most on (learned), fire if ≥ K strong back-and-forth swings (|rate| > 40 °/s) and range ≥ A;
- **logistic:** logistic regression (balanced classes, L2, numpy gradient descent) on 23 window features (per gyro axis std/max/min/range/swings/peaks, gyro magnitude, dominant-axis share, accel spread), firing when 2 windows in a row score ≥ P;
- settings fitted on the training clips by **score = recall − 0.5 × false triggers per minute**;
- **5-fold cross-validation over whole clips** (recall on held-out nod clips; false triggers/min on held-out normal clips);
- the better one is saved to `data/gestures/model.json`; a 2 s refractory time after each detection.
- **Speed fix:** the first version recomputed the features for every setting and fold (56 s on the laptop). Now each clip's features are computed once (`Clip`) and settings are tried with matrix operations: **1.4 s**, the same results.
- `testing/test_gesture_synth.py`: synthetic double nods vs synthetic normal movement (turns, walking, **single ordinary nods**):
  - logistic 20/20 caught, 0 false triggers in 4 min; rule 19/20, 0;
  - the live (row-by-row) detector and the fast training count give the same answer on 14 clips (0 mismatches);
  - 0.3 ms per window.

**`nod_control.py` + `main.py`:**
- every row → the live detector; a detection is remembered (the page's flash/beep);
- if the nod action is on, it queues `__nod__` when the glasses are idle;
- that runs the fixed plan `identify → say "It looks like {object}"` with **no LLM**;
- the status shows the nod model and the count.

**`/nod.html`** (phone page; routes `/api/nod/live|record|undo|train|enable` in `web.py`):
- live gyro plot + the detector score vs its threshold;
- "Record a nod" (beep → 3 s);
- "Record 30 s of normal movement" (countdown);
- undo; Train (the table of both detectors: caught / false triggers held out; ✓ = chosen);
- "Try it" (flash + beep per detection);
- a switch for "a nod makes the glasses say what they see" (switch it off while practising).

**Bug fixed while building:** the nod routes were first inserted in the middle of the photo routes (the photo take/undo/counts were moved into the nod section and would have pointed at the nod functions). pyflakes caught it.

**Tested on the board (laptop, through the routes):**
- the page loads;
- the stream: 100 rows in a 4 s view at 25 Hz plotted (50 Hz underneath), **0 gaps over 5 s**, gyro about 0 °/s at rest;
- recording 2 s took 2.2 s, 0 gaps; undo deleted it;
- training with no data → "record at least 5 nods and 2 normal-movement clips first".

## 2026-12-07: Hudson trained the nod detector ("that worked"); the nod beep on the Listen page
**Hudson's recordings:** 20 nods + 4 × 30 s normal movement (2.0 min). Trained on the board in 4.6 s (`results/nod_detector.json`). 5-fold cross-validation, held-out clips:

| detector | nods caught | false triggers (held-out normal) | score (recall − 0.5 × false/min) |
|---|---|---|---|
| **rule (chosen)** | **19/20** | **0 in 2.0 min** | 0.95 |
| logistic regression | 20/20 | 1 in 2.0 min (0.5/min) | 0.75 |

- **The chosen rule:** gyro axis 1, at least 1 strong swing (> 40 °/s), and a range of at least **466 °/s** in the 1.5 s window. Hudson's nod is much more vigorous than ordinary head movement, so a simple amplitude rule separates them.
- **Honest caveat:** only 2 minutes of normal movement. "0 false triggers in 2 min" can't show a false rate below about 1 per few minutes; more normal recordings (about 10 min, including walking and fast head turns) would make the false-trigger number meaningful. A vigorous head shake on the same axis could also pass a pure amplitude rule.

**Hudson's change:** the **Listen page beeps on every detected nod** (the same two tones as the trainer: 1320 Hz then 1760 Hz), so the wearer knows the nod registered, and the history shows "nod detected: looking…" (or "busy or nod action off").
- `main.py` sends a "nod" message to every open page as soon as a nod is detected, *before* the identify step starts. It beeps even when the glasses are busy.
- `app.js` has one shared audio context for all tones.

## 2026-12-08: Stage 5.1 (wake word + spoken questions): built and tested on the laptop; on the board, not yet heard a real voice
**Network:** the board was on **Keeb Haus 5g at 192.168.1.137** (it picked that saved network itself). The laptop is at 192.168.0.187 on the same WiFi, and the router passes traffic between the two ranges. An early probe missed it (timing); a port scan found it.

**Speech model:** Vosk `vosk-model-small-en-us-0.15` (offline, 68 MB unpacked).
- On the laptop in `Final/voice/models/` (gitignored), and on the board in `~/ArduinoApps/smart-glasses/models/` (downloaded on the board; the sha256 matches the laptop's copy).
- `vosk` was added to the app's requirements.

**`smart-glasses/python/voice.py`:**
- `VoiceEngine` (16 kHz audio chunks → events "wake" / "question") and `Voice` (reads the webcam mic with `arecord` in a thread; events to main.py; audio is never saved; paused while the glasses answer).
- `settings.py`: `data/settings.json` (wake word, voice on/off).

**Wake-word design, measured** (`testing/test_voice_synth.py`: Windows SAPI voices David + Zira × 3 speeds; 24 "wake word + question" clips, 60 should-not-wake sentences incl. "hey classes", "the glasses are on the table"; clean and with noise):

| strategy | woke (clean / SNR 10 dB) | false wakes /60 (clean / SNR 10) | note |
|---|---|---|---|
| A: grammar [wake, [unk]] (first version) | 24/24 / 24/24 | 18 / 30-33 | anything starting "hey ..." is pulled to the wake word |
| A + word confidence ≥ 0.9 | 24/24 / 24/24 | 12 / 13 | |
| B: grammar + hand-picked sound-alikes + conf ≥ 0.9 | 24/24 / 24/24 | 2 / 3 | needs per-wake-word sound-alikes |
| B with a GENERAL word list | 24/24 / crash | 12 / crash | **Vosk grammar mode segfaulted** (also with a 2-word grammar entry) |
| C: full model, wake phrase in the text | 24/24 / 12/24 | 1 / 1 | noise blurs "hey" → "a/the glasses" |
| **chosen: full model + phrase rule** | **24/24 / 20/24** | **1 / 2** (only "hey classes") | no grammar → no crash; any wake word works at once |

- The phrase rule: an utterance that STARTS with the exact wake phrase (the rest of it is the question), or that is ONLY the wake phrase with its first word blurred ("a glasses"). The question is the rest of the utterance or the next one (5 s with no speech or 8 s in all → "not caught").
- **Questions right:** 17/24 clean, 12/24 at SNR 10. The misses are mostly **"yaw" heard as "york"** (a rare word for the small model; spoken IMU questions should use pitch/roll), and "light" → "like/life" in noise.
- **Speed:** 0.175 s of CPU per second of audio on the laptop.

**On the board** (`main.py`, `web.py`, `assets/`):
- **wake** → the Listen page plays a rising tone, the **5 mm LED is on while the question is recorded** (privacy), the matrix shows "?";
- **question** → safety filter → LLM (repair channel "voice") → `for_voice()`: reply → say, cannot_do → said, status → said; nothing understood → "Sorry, I didn't catch that.";
- the command queue now carries the source (mqtt / nod / voice); the log records it;
- a **Voice questions** card on the Listen page: wake word + listen on/off + Save (`/api/settings`). Words not in the model's vocabulary or > 3 words are refused; a short single word gets a warning. The voice state is shown.

**Board status when paused:**
- the app with voice started; the model loaded in **2.7 s**;
- at first **"no microphone"**: inside the App Lab container `/proc/asound/cards` doesn't exist. `find_mic()` now parses `arecord -l` (checked: it lists `card 0: camera`). That fix was **deployed, but not yet confirmed**: right after the deploy the board stopped answering (WiFi blip or power, unknown). Hudson paused here.

### Next (Stage 5.1, continue)
1. ~~Board reachable → listening, CPU~~: done (listening; ~44% of one core).
2. Hudson: open the Listen page, Start audio, say "hey glasses" ... "what is in front of me?". Check the tone, LED, answer, false wakes while talking normally.
3. If the board went down from power again: a solid 5 V / 3 A supply (the LLM + Vosk + camera together).

## 2026-12-08: a TRAINED "hey glasses" wake-word detector (works for any voice without training on it)
Hudson: the Vosk text-matching wake word "doesn't work very well" in real use. The wake word is now fixed to **"hey glasses"**.

**How it works for anyone's voice:** it was trained once on hundreds of different (synthetic) voices, so it learns the word, not a person.
- **Training speech:** Piper TTS `en_US-libritts_r-medium` = **904 speakers** (LibriTTS-R, real people's voices). `Final/voice/wake/make_wake_data.py`: per speaker 3 × "hey glasses" (random speed / expressiveness / punctuation), 2 near-misses ("hey classes", "the glasses", "okay glasses", "hey there" ...) and 2 sentences.
  - **Every 9th speaker (101) is held out:** never trained on, only tested.
- **Features:** openWakeWord's pretrained ONNX models (melspectrogram + Google speech embedding, Apache-2.0, copied into `smart-glasses/wake_data/`). One 96-number embedding per 80 ms of the last 0.79 s; the detector sees the last 16 (about 1.3 s).
  - `smart-glasses/python/wake_features.py` is shared by training and the board.
  - **Bug found:** my first streaming code placed its 80 ms steps 160 samples off the training grid; batch vs stream differed by up to 6.7. Fixed (absolute sample positions). Now identical (max difference 0) for chunks of 333 / 1000 / 4000 samples.
- **Augmentation:** a 2 s canvas of silence / white / pink / brown noise / quiet babble, random gain, synthetic room echo, a cheap-mic band-pass; the phrase ends at a random point near the end.
- **Model:** a small MLP (16×96 → 96 → LayerNorm → 96 → 1), PyTorch on the laptop, **exported to numpy** (`wake_data/hey_glasses.npz`). The numpy forward pass equals torch (0.997494 both). Fires after 2 high windows in a row, then is quiet for 2 s. `smart-glasses/python/wake_detector.py`.

**Round 1** (only 50 sentences + 25 near-misses as negatives): caught 98% of held-out voices at 0.9, but **~100 false wakes/hour**. It learned "not these sentences" instead of "not anything else".

**Round 2:**
- **+10,848 clips of random 3–9-word sequences** from the 10,000 most common English words (`make_wake_negatives.py`, `common_words.txt`; sequences with "hey glasses" discarded);
- **2 rounds of hard-negative mining** (the windows of training negatives the detector wrongly scored ≥ 0.3 were added as negatives: 1.3%, then 0.4%).
- 17,176 clips, 29,499 training windows + 2,206 mined. Training: 15 min on the laptop.
- Held-out results (101 new voices; false wakes on **3.2 h** of held-out speech + noise; `results/wake_word.json`):

| threshold | caught (held-out voices) | false wakes / hour | Windows SAPI voices caught |
|---|---|---|---|
| 0.9 | 97.7% | 9.1 | 2/3 |
| 0.95 | 96.0% | 5.3 | 2/3 |
| 0.98 | 94.4% | 2.2 | 2/3 |
| **0.99 (used)** | **90.1%** | **1.3** | 2/3 |
| 0.995 | 82.5% | 0.6 | 2/3 |

- The automatic rule (≤ 1/hour) picked 0.995; **0.99 is used** because it misses half as many wake words for about 1 false wake an hour.
- A false wake only gives a tone, 5 s of listening, then "didn't catch that".
- **Weak spot:** the two Windows voices (not from Piper) only woke it 2 times in 3. Voices unlike the training ones are less reliable, so real people need to try it.

**voice.py v2:**
- the trained detector listens all the time;
- **Vosk only writes down the question after the wake**, with 0.3 s of pre-roll, so "hey glasses what's this" in one breath keeps its first word;
- the wake-word setting was removed; the Listen page shows the fixed wake word, voice on/off and a **live wake-score bar**.

**On the board** (Keeb Haus 5g, 192.168.1.137):
- deployed; status **"listening for 'hey glasses'"**, score 0.002 at rest, mic level 2028. So the **mic fix (`arecord -l`) is confirmed**.
- The whole app uses about **44% of one core** while listening (load average 0.93 of 4).

## 2026-12-08: a "how sure it must be" slider for the wake word
- Hudson: saying "hey glasses", the detector was "moderately sure but not super sure", so it didn't reach 0.99.
- **The Listen page's Voice card:**
  - a slider from 50% to 99.5% (saved as `wake_threshold` in `data/settings.json`, applied to the running detector at once);
  - a red line on the live score bar where it wakes;
  - **"best in the last 3 s"** (`WakeDetector.peak()`, the last 40 scores), so a short peak isn't missed by the 0.4 s page refresh;
  - a hint with the measured trade-off near the chosen setting (from `results/wake_word.json`, e.g. 95% → about 96% caught, about 5 false wakes/hour).
- Tested through `/api/settings`: 0.95 then back to 0.99, applied live; the peak is reported.
- For the write-up: the synthetic training voices are cleaner than a real voice through the webcam mic, so real scores run lower. Lowering the threshold trades more false wakes for fewer misses. Hudson's chosen setting and his real-world miss/false-wake counts belong in the results.

## 2026-12-08: MQTT first: it overrides voice and nod; the LLM on 3 cores
Hudson: "now it isn't listening to mqtt. mqtt should be the most important thing. have it override everything else."

**What was wrong** (from `command_log.jsonl` and the llm-server timings):
- An MQTT command ("put a heart on the screen") took **86.7 s** to plan, and a voice one 104.7 s. Generation fell from ~3 to **0.22 tokens/s**.
- The prompt cache was fine (9–25 new tokens) and there was **no swapping** (zram 4 KB used, 2.6 GB free).
- The cause is CPU contention: llama.cpp on all **4** cores collapses whenever anything else needs a core (the wake-word detector, Vosk, the camera model at 4 threads, the app).

**Fixes:**
- **LLM on 3 threads** (`setup_llm.py THREADS = 3`), the camera model on 2 (`identify.py`), so one core is left for the app.
  - Measured with the wake detector running alongside: prompt 3.2 tokens/s, generation **2.2 tokens/s, steady**. An MQTT plan takes about **20 s** (19.3–26.5 s) instead of 11 s on an idle board / 87 s when contended.
- **MQTT has priority** (`main.py`):
  - a priority queue (MQTT, then voice, then nod);
  - an MQTT command arriving while voice/nod work runs sets `interrupt`;
  - while an MQTT command is queued or running, no nod is queued and a finished voice question is dropped (logged);
  - the voice listener is paused while any command runs.
- **Interrupting really stops the work:**
  - the planner streams the LLM answer, and a watcher thread **shuts the connection** the moment the flag is set (llama-server then stops generating);
  - every skill step and wait checks the flag (matrix scroll, `wait`, waiting for the phone to finish speaking).
  - Board test (`testing/test_interrupt_board.py`): flag set at 1.5 s → planner stopped at **1.50 s**. The first version checked only between streamed tokens and took 7.8 s (the LLM sends nothing while it reads the prompt).
- **After the deploy:** `/status` in 0.3 s; "write Hi on the LED matrix and then tell me over MQTT that it is done" → "I am done" in 24.1 s.
- **Seen once at start-up:** `ValueError: Too many packets in payload` from the web page's Socket.IO library (a phone page reconnecting with a backlog); the app kept running.

## 2026-12-08: the 5 mm LED removed (broken)
- Hudson: "the blue led isn't working". The board check showed the code side was fine: sketch v5, D13 = PB13 is a plain GPIO in the Zephyr pin map, and `led_mode` 2 (blink) and 1 (on) were accepted. Hudson: the LED is broken; remove it from the code.
- **Removed:**
  - the sketch's LED (pin, `updateLed`, `led_mode`; now **sketch v6**);
  - the `led` skill (`skills_spec.SKILLS`; the grammar and prompt follow automatically);
  - `skills.led` and the "LED on before the picture" step in `identify`;
  - `main.apply_led` and its state (camera-on / listening / "no audio" patterns);
  - the page texts; `testing/led_check_board.py`.
- **LLM test sets:** the 8 LED commands (6 in `command_set.py`, 2 in the hold-out) are now **out of domain** (must be refused). Benchmark results before this date used the old skill list with `led`.
- **Lost with it:** the visible "camera / mic is on" indicator for people nearby (PLAN section 8, privacy).
- Checked on the board: sketch version 6, listening; all 80 expected plans pass the checker.

### Next
- **Hudson:** reload the Listen page and check the nod beep. Optionally record more normal movement (about 10 min) for a meaningful false-trigger number.
- Stage 5.1: the wake word + voice questions (the webcam mic → speech to text → LLM).
- Hudson (any time): try a headset and a locked screen with the Listen page.
- **Hudson:** point the glasses at real objects and try identify. Also re-take the keyboard photos (lost) if wanted.
- Re-measure the speeds with 4 threads on a solid 5 V / 3 A supply (laptop/power-bank power was marginal).
- Stage 4, part 3: the microphone (speech to text) and the wake word.

## Videos (2026-12-08)

- **Movie 1 (system, 60 s, captions, no voice-over):** `videos/system_movie.mp4`, made by `videos/make_system_movie.py`.
  - Drawn paper cut-outs, posed "on twos" (6 poses/s) with hand-placed wobble.
  - The sound is the app's real tones (nod beep, listening tone), plus paper taps.
  - Scenes: title, hardware, nod, identify, voice, MQTT plan, refusal, end card. To change a caption, edit `CAPTIONS` and re-run (about 30 s).
- **Movie 2 (transformer, 2–4 min, Hudson's voice-over):** the script is in `videos/transformer_script.md` (11 sections, about 3 min 20 s). Waiting for Hudson's recordings; then fetch the real tokens and next-token probabilities from the board's llama-server.
- **Movie 2 rendered (2026-12-09):** `videos/transformer_movie.mp4` (3:17), made by `videos/make_transformer_movie.py` from "Voice Recording.m4a".
  - Retakes: the last take of each part is used (`SECTIONS`). The movie soundtrack was re-transcribed to check this.
  - Pictures are timed to Vosk word times (`transcribe_voice.py` -> `data/voice_words.json`).
  - Real data: the token split and IDs come from Qwen2.5's tokenizer (`data/qwen2.5_tokenizer.json`).
  - The next-token bars (parts 8-9) and attention weights (part 5) are illustrations, marked on screen (the board was off). To use real bars, set `NEXT_TOKEN` + `NEXT_TOKEN_IS_REAL` and re-run (~1 min).
- The 1-min movie now shows chemistry goggles with the parts taped on (not a 3D-printed frame).
