"""Put llama.cpp and the command-LLM candidates on the UNO Q.

    python Final/llm/setup_llm.py build        # build the llama-cpp image on the board (~30+ min the first time)
    python Final/llm/setup_llm.py models       # download the candidate models into ~/models
    python Final/llm/setup_llm.py serve NAME   # (re)start the llm-server container with model NAME
    python Final/llm/setup_llm.py stop         # stop it
    python Final/llm/setup_llm.py status

Uses tools/deploy.py to reach the board, like every other script in this repo.
The server runs in its own container ("llm-server", host network, port 8090)
next to the Smart Glasses App Lab app, which talks to it over HTTP.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "tools"))
import deploy as D  # noqa: E402

BUILD_DIR = "/home/arduino/llm_build"
MODELS = "/home/arduino/models"
IMAGE, CONTAINER, PORT = "llama-cpp", "llm-server", 8090
# name: (file, url). The two command-LLM candidates of PLAN.md section 6b.
CANDIDATES = {
    "qwen2.5-0.5b": ("qwen2.5-0.5b-instruct-q4_k_m.gguf",
                     "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    "qwen2.5-1.5b": ("qwen2.5-1.5b-instruct-q4_k_m.gguf",
                     "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"),
}
CTX = 2048
THREADS = 3                 # leave one core for the app (wake word, IMU, camera): with all 4, llama.cpp collapses to ~0.2 tok/s whenever anything else runs


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    board = D.find_board()
    if cmd == "build":
        D.remote(board, f"mkdir -p {BUILD_DIR}", check=True)
        D.push(board, [str(HERE / "docker" / "Dockerfile")], BUILD_DIR)
        r = D.remote(board, f"cd {BUILD_DIR} && docker build -t {IMAGE} . 2>&1 | tail -25", timeout=7200)
        D.remote(board, f"docker run --rm {IMAGE} cat /llama_commit.txt")
        sys.exit(0 if r is not None and r.returncode == 0 else 1)
    if cmd == "models":
        D.remote(board, f"mkdir -p {MODELS}", check=True)
        for name, (fname, url) in CANDIDATES.items():
            print(f"{name}: {fname}")
            D.remote(board, f"cd {MODELS} && curl -L -C - --fail -o {fname} '{url}' -s -S && ls -la {fname}",
                     timeout=3600)
        return
    if cmd == "serve":
        name = sys.argv[2]
        fname = CANDIDATES[name][0]
        D.remote(board, f"docker rm -f {CONTAINER} >/dev/null 2>&1; docker run -d --name {CONTAINER} "
                        f"--restart unless-stopped --network host -v {MODELS}:/models:ro {IMAGE} "
                        f"llama-server -m /models/{fname} --host 0.0.0.0 --port {PORT} -c {CTX} -t {THREADS} "
                        f"--parallel 1 --no-webui", check=True)
        D.remote(board, f"for i in $(seq 1 60); do curl -s localhost:{PORT}/health | grep -q ok && break; sleep 2; done; "
                        f"curl -s localhost:{PORT}/health; echo; docker stats --no-stream --format '{{{{.MemUsage}}}}' {CONTAINER}")
        return
    if cmd == "stop":
        D.remote(board, f"docker rm -f {CONTAINER}")
        return
    if cmd == "status":
        D.remote(board, f"docker ps --format '{{{{.Names}}}} {{{{.Status}}}}'; ls -la {MODELS}; "
                        f"curl -s localhost:{PORT}/props | head -c 400")
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
