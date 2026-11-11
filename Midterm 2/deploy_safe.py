"""Copy what the board needs into the app folder, then deploy it to the UNO Q.

The board app (finger-safe/) uses the same config.py, camera.py, paper_box.py,
finger_net.py and safe.py as the laptop, plus the trained model and the
calibration. This copies them into finger-safe/python/ (so there's only ever
one version of each to edit, the one in this folder) and then runs
tools/deploy.py finger-safe.

    python deploy_safe.py                    # copy + deploy
    python deploy_safe.py --copy-only        # just copy (e.g. to look at the app folder)
    python deploy_safe.py --use-laptop-calibration   # also delete the board's own calibration,
                                                     # so it uses the laptop's calibration.json again
"""

import argparse
import shutil
import subprocess
import sys

import config

APP = config.DIR / "finger-safe"
APP_PY = APP / "python"
REMOTE_PY = "/home/arduino/ArduinoApps/finger-safe/python"
MODULES = ["config.py", "camera.py", "paper_box.py", "finger_net.py", "safe.py"]
DEPLOY = config.DIR.parent / "tools" / "deploy.py"


def copy_files():
    for name in MODULES:
        shutil.copy2(config.DIR / name, APP_PY / name)
    if not config.MODEL_JSON.exists():
        raise SystemExit(f"No trained model at {config.MODEL_JSON}: run train.py first.")
    (APP_PY / "models").mkdir(exist_ok=True)
    shutil.copy2(config.MODEL_JSON, APP_PY / "models" / config.MODEL_JSON.name)
    copied = MODULES + [f"models/{config.MODEL_JSON.name}"]
    for path in (config.CALIBRATION_FILE, config.EMPTY_BOX_FILE):
        if path.exists():
            shutil.copy2(path, APP_PY / path.name)
            copied.append(path.name)
    print("Copied into finger-safe/python/: " + ", ".join(copied))
    if not config.CALIBRATION_FILE.exists():
        print("(no calibration.json: the board will look for the paper every frame until you hold its button "
              "2.5 s with nothing on the paper)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy-only", action="store_true")
    ap.add_argument("--use-laptop-calibration", action="store_true")
    args = ap.parse_args()
    copy_files()
    if args.copy_only:
        return
    if args.use_laptop_calibration:
        subprocess.run([sys.executable, str(DEPLOY), "--cmd",
                        f"rm -f {REMOTE_PY}/board_calibration.json {REMOTE_PY}/board_calibration_empty.png"],
                       cwd=config.DIR.parent)
    raise SystemExit(subprocess.run([sys.executable, str(DEPLOY), "finger-safe"], cwd=config.DIR.parent).returncode)


if __name__ == "__main__":
    main()
