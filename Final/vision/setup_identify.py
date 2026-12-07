"""Put the identify skill's object model on the board (MobileCLIP-S0 vision encoder, 45.5 MB ONNX).

    python Final/vision/setup_identify.py
Downloads it straight from Hugging Face onto the board, into the app folder
(~/ArduinoApps/smart-glasses/models/mobileclip_s0/), so it isn't in git or copied on every deploy.
The small parts (vocab.json, text_embeds_mobileclip_s0.npy) are in smart-glasses/vision_data and
are deployed with the app. Rebuild those with Final/vision/build_vocab.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import deploy as D  # noqa: E402

DEST = "/home/arduino/ArduinoApps/smart-glasses/models/mobileclip_s0"
URL = "https://huggingface.co/Xenova/mobileclip_s0/resolve/main/onnx/vision_model.onnx"

board = D.find_board()
D.remote(board, f"mkdir -p {DEST} && cd {DEST} && curl -L -C - --fail -s -S -o vision_model.onnx '{URL}' "
                f"&& ls -la vision_model.onnx && sha256sum vision_model.onnx", check=True, timeout=1800)
