"""Settings for the HW8 route guide.

It runs in one of two places:
  - ON THE UNO Q (normal): in its own Docker container next to the stair step
    tracker app (deploy_guide.py sets ROUTE_GUIDE_ON_BOARD=1). The broker is
    on the same board (127.0.0.1), and the walks and models live in the
    container's /data volume (~/route_guide/data on the board).
  - On the laptop (testing / the old way): the stair step tracker's modules are
    imported (config for the topics and the broker search, mqttlib). They are
    only imported, never edited.
"""

import os
import sys
from pathlib import Path

GUIDE_DIR = Path(__file__).resolve().parent
ON_BOARD = os.environ.get("ROUTE_GUIDE_ON_BOARD") == "1"
DATA_DIR = Path(os.environ.get("ROUTE_GUIDE_DATA", GUIDE_DIR / "data"))   # data/<route>/route.json, walks/, model.json
WEB_DIR = GUIDE_DIR / "web"
DEFAULT_ROUTE = os.environ.get("ROUTE_GUIDE_ROUTE", "route1")

HTTP_PORT = 8080
MAX_WALKS = 10                         # training walks per route
PREROLL_S = 5.0                        # events kept from before Start (warms up the heading filter)
STATE_TIMEOUT_S = 2.0                  # board "offline" after this long without a state message
SAMPLE_HZ = 50
PORT = 1883

# The stair step tracker's topics (the same strings as its config.py / main.py)
TOPIC_STATE = "ME193/hudson/hw8/steps/state"
TOPIC_RAW = "ME193/hudson/hw8/steps/raw"

if ON_BOARD:
    TRACKER_DIR = None

    def find_broker():
        return "127.0.0.1"             # the Mosquitto container on this board (the guide uses host networking)

    def broker_candidates():
        return ["127.0.0.1"]
else:
    TRACKER_DIR = GUIDE_DIR.parent / "stair_step_tracker"
    if str(TRACKER_DIR) not in sys.path:
        sys.path.insert(1, str(TRACKER_DIR))
    import config as tracker_config  # noqa: E402  (the tracker's config: broker search, stepnet path)
    assert tracker_config.TOPIC_STATE == TOPIC_STATE and tracker_config.TOPIC_RAW == TOPIC_RAW
    find_broker = tracker_config.find_broker
    broker_candidates = tracker_config.broker_candidates
