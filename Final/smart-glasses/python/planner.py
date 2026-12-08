"""Command text -> a checked plan (Stage 4): safety filter -> LLM (grammar) -> plan checker.

The LLM is the llama-server container on the same board (Qwen2.5-1.5B-Instruct,
chosen in Stage 3), reached from the App Lab container at the Docker host
address. Its answer is constrained by the JSON grammar (grammar.py), then checked
by skills_spec.check_plan. A plan with problems is never run: the user gets a
"Sorry" with the reason. If the LLM server is down, the Stage 1 fixed parser
still handles "type X on the matrix" and /status, and says the LLM is offline.
"""

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import fixed_commands
import grammar
import prompt
import safety
import skills_spec

LLM_URL = "http://172.17.0.1:8090"     # llm-server on the board (host network), seen from the App Lab container
FORMAT = "json"                        # Stage 3 choice: JSON + grammar
TIMEOUT_S = 180


class Interrupted(Exception):
    """An MQTT command came in: drop this (voice / nod) work at once."""


class Planner:
    def __init__(self, log=print):
        self.log = log
        self.state = "starting"          # starting / warming up / ready / offline
        self.model = None
        self.last_ms = None
        threading.Thread(target=self._warm_up, daemon=True).start()

    # ------------------------------------------------------------ the LLM
    def _post(self, msgs, timeout=TIMEOUT_S):
        body = {"messages": msgs, "temperature": 0.0, "max_tokens": 200, "cache_prompt": True,
                "grammar": grammar.GBNF[FORMAT]}
        req = urllib.request.Request(LLM_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        return out["choices"][0]["message"]["content"]

    def _post_stream(self, msgs, abort, timeout=TIMEOUT_S):
        """Like _post, but streamed and interruptible: a watcher thread shuts the connection the moment
        `abort` is set (an MQTT command came in), even while the LLM is still reading the prompt and
        sending nothing. llama-server then stops, so the cores are free for the MQTT command.
        (Checking only between streamed tokens took 7.8 s to react, measured on the board.)"""
        body = json.dumps({"messages": msgs, "temperature": 0.0, "max_tokens": 200, "cache_prompt": True,
                           "grammar": grammar.GBNF[FORMAT], "stream": True})
        host, port = LLM_URL.split("//")[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
        finished = threading.Event()

        def watch():
            while not finished.is_set():
                if abort.wait(0.05):
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except (OSError, AttributeError):
                        pass
                    return

        parts = []
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            threading.Thread(target=watch, daemon=True).start()
            resp = conn.getresponse()
            for raw in resp:
                if abort.is_set():
                    raise Interrupted()
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {})
                except (ValueError, KeyError, IndexError):
                    continue
                parts.append(delta.get("content") or "")
        except (OSError, http.client.HTTPException):
            if abort.is_set():
                raise Interrupted()
            raise
        finally:
            finished.set()
            conn.close()
        if abort.is_set():
            raise Interrupted()
        return "".join(parts)

    def _warm_up(self):
        """Read the long system prompt once at start-up (about 2 minutes), so commands are fast after that."""
        while True:
            try:
                with urllib.request.urlopen(LLM_URL + "/props", timeout=10) as r:
                    self.model = json.loads(r.read()).get("model_path", "").split("/")[-1]
                self.state = "warming up"
                t0 = time.time()
                self._post(prompt.messages("write hi on the matrix", FORMAT))
                self.state = "ready"
                self.log(f"LLM ready ({self.model}); warm-up took {time.time() - t0:.0f} s")
                return
            except Exception as exc:
                self.state = "offline"
                self.log(f"LLM not reachable yet ({exc}); retrying in 15 s")
                time.sleep(15)

    # ------------------------------------------------------------ commands
    def plan(self, text, channel="mqtt", abort=None):
        """-> (plan list, how) where how says which path made it (for the log and /status)."""
        text = (text or "").strip()
        if fixed_commands.STATUS.match(text):                       # instant, no model needed
            return [{"skill": "status"}], "fixed"
        why = safety.check(text)
        if why:
            return [{"skill": "cannot_do", "reason": why}], "safety filter"
        if self.state == "offline":
            plan = fixed_commands.parse(text)
            if plan[0]["skill"] == "cannot_do":
                plan = [{"skill": "cannot_do", "reason": "My language model is offline right now, so I only "
                         "understand simple commands like: type \"Hi\" on the LED matrix."}]
            return plan, "fixed (LLM offline)"
        t0 = time.time()
        try:
            answer = (self._post_stream(prompt.messages(text, FORMAT), abort) if abort is not None
                      else self._post(prompt.messages(text, FORMAT)))
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            self.state = "offline"
            threading.Thread(target=self._warm_up, daemon=True).start()
            self.log(f"LLM error: {exc}")
            return self.plan(text, channel, abort)                  # falls back to the fixed parser
        self.last_ms = round(1000 * (time.time() - t0))
        obj, problems = skills_spec.parse_any(answer, FORMAT)
        repairs = []
        if obj is not None:                    # fixed repair of the LLM's known mistakes, then check again
            obj, repairs = skills_spec.repair_plan(obj, text, channel=channel)
            problems = skills_spec.check_plan(obj)
            if repairs:
                self.log(f"plan repaired ({'; '.join(repairs)}): LLM said {answer!r}")
        if problems or obj is None:
            self.log(f"plan rejected: {answer!r}: {problems}")
            return [{"skill": "cannot_do", "reason": "I couldn't make a safe plan for that ("
                     + "; ".join(problems)[:150] + ")."}], "LLM (rejected by the checker)"
        plan = obj["plan"]
        # "... send back on topic fred": the grammar has no topic field, so a fixed rule adds it to the replies
        m = fixed_commands.REPLY_TOPIC.search(text)
        if m and m.group(1).lower() != "mqtt":
            for step in plan:
                if step.get("skill") == "reply":
                    step["topic"] = m.group(1)
        return plan, f"LLM ({self.last_ms / 1000:.1f} s)" + (f", repaired: {'; '.join(repairs)}" if repairs else "")
