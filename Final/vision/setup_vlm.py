"""The small vision-language models (VLMs) on the UNO Q, for the object-model comparison (PLAN 6a, candidate B).

    python Final/vision/setup_vlm.py models          # download SmolVLM-256M/500M (+ their image encoders) into ~/models
    python Final/vision/setup_vlm.py serve NAME [THREADS]   # (re)start vlm-server (port 8091); THREADS default 4
    python Final/vision/setup_vlm.py stop

Uses the same llama-cpp image as the command LLM (Final/llm/setup_llm.py), which was built with
llama.cpp's multimodal library: llama-server takes the image encoder with --mmproj.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import deploy as D  # noqa: E402

MODELS = "/home/arduino/models"
IMAGE, CONTAINER, PORT = "llama-cpp", "vlm-server", 8091
VLMS = {
    "smolvlm-256m": ("ggml-org/SmolVLM-256M-Instruct-GGUF", "SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"),
    "smolvlm-500m": ("ggml-org/SmolVLM-500M-Instruct-GGUF", "SmolVLM-500M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"),
}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    board = D.find_board()
    cmd = sys.argv[1]
    if cmd == "models":
        for name, (repo, model, mmproj) in VLMS.items():
            for f in (model, mmproj):
                D.remote(board, f"cd {MODELS} && curl -L -C - --fail -s -S -o {f} "
                                f"'https://huggingface.co/{repo}/resolve/main/{f}' && ls -la {f}", timeout=3600)
        return
    if cmd == "serve":
        repo, model, mmproj = VLMS[sys.argv[2]]
        threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4      # 2 = less power (laptop / weak power bank)
        D.remote(board, f"docker rm -f {CONTAINER} >/dev/null 2>&1; docker run -d --name {CONTAINER} --network host "
                        f"-v {MODELS}:/models:ro {IMAGE} llama-server -m /models/{model} --mmproj /models/{mmproj} "
                        f"--host 0.0.0.0 --port {PORT} -c 4096 -t {threads} --parallel 1 --no-webui", check=True)
        D.remote(board, f"for i in $(seq 1 60); do curl -s localhost:{PORT}/health | grep -q ok && break; sleep 2; done; "
                        f"curl -s localhost:{PORT}/health; echo; docker stats --no-stream --format '{{{{.MemUsage}}}}' {CONTAINER}")
        return
    if cmd == "stop":
        D.remote(board, f"docker rm -f {CONTAINER}")
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
