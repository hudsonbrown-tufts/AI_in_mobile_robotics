"""The safe's state machine: button, the 3-digit code, the pinky lockout, open / closed (no camera or hardware here).

BOARD: moves to the UNO Q; python/main.py feeds it button presses and the
finger counts that locked in, and shows what it says on the LED and matrix.

    CLOSED  --button-->  ENTERING (LED on, 3 digits, ENTRY_TIMEOUT_S to do it)
    ENTERING: a digit counts when a count 0-5 (0 = a fist) locks in (steady and confident)
              and it's different from the digit before it. Each digit is checked
              against its place in the code at once:
              -> right digit: the LED flashes (then on, waiting for the next one)
              -> wrong digit: the LED goes dark, "NO", back to CLOSED (press to try again)
              -> all 3 right:             OPEN (the LED flashes 5 times, the lock turns OPEN_DEGREES)
              -> a PINKY locks in:        LOCKOUT (below)
              -> button again, or time runs out: back to CLOSED
    LOCKOUT:  the normal code is locked out. The LED flashes and the safe waits
              for SPECIAL_CODE instead (same digit rules; a right digit flashes,
              a wrong one makes the LED go dark for a moment and the special code
              starts over). All 3 right -> back to ENTERING the normal code (LED on,
              3 new digits, timer restarts). The lockout is saved:
              a timeout, the button or a restart doesn't clear it; the next button
              press goes straight back to waiting for the special code.
    OPEN    --button-->  CLOSED, no code needed (the lock turns back)

The door state and the lockout are saved to a file every time they change, so
after a restart the safe remembers them. With no file yet it starts CLOSED, not locked out.
"""

import json
import time

import config

LED_OFF, LED_ON, LED_SLOW, LED_FAST, LED_FLASH, LED_LOCKOUT, LED_UNLOCKED = 0, 1, 2, 3, 4, 5, 6
RESULT_S = 2.5          # how long "NO" / "CLOSED" stays up after a change
UNLOCKED_S = 5 * (0.25 + 1.0)   # the unlock signal (sketch LED mode 6): 5 x (on 0.25 s, off 1 s)
FLASH_S = 0.6           # a right digit: the LED flashes (sketch mode 4: two quick blinks), then back to on
WRONG_DARK_S = 1.5      # a wrong special digit: the LED is dark this long, then flashes (waiting) again


class Safe:
    def __init__(self, state_file, code=config.SECRET_CODE, special_code=config.SPECIAL_CODE,
                 timeout_s=config.ENTRY_TIMEOUT_S, clock=time.monotonic):
        config.check_code(code)
        config.check_code(special_code, "SPECIAL_CODE")
        self.state_file = state_file
        self.code = tuple(code)
        self.special_code = tuple(special_code)
        self.timeout_s = timeout_s
        self.clock = clock
        self.door, self.lockout = self._load()   # where the lock should be; normal code locked out?
        self.entering = False
        self.digits = []
        self.started = 0.0
        self.message = None               # (text, led mode, until) shown for a moment after a change
        self.events = []                  # what happened, for the log and MQTT

    # ---------------------------------------------------------------- saving
    def _load(self):
        try:
            saved = json.loads(self.state_file.read_text(encoding="utf-8"))
            door = saved.get("door") if saved.get("door") in ("open", "closed") else "closed"
            return door, bool(saved.get("lockout", False))
        except (FileNotFoundError, ValueError):
            return "closed", False        # first start: closed, not locked out

    def _save(self):
        self.state_file.write_text(json.dumps({"door": self.door, "lockout": self.lockout, "t": time.time()}),
                                   encoding="utf-8")

    def set_door(self, door):
        """Tell the safe where the lock is (e.g. it was moved by hand). No code, no motion."""
        if door in ("open", "closed") and door != self.door:
            self.door = door
            self.entering = False
            self._save()
            self._event(f"door set to {door}")

    # ---------------------------------------------------------------- inputs
    def press(self):
        """The button was pressed."""
        now = self.clock()
        if self.door == "open":
            self.door = "closed"
            self._save()
            self.message = ("CLOSED", LED_SLOW, now + RESULT_S)
            self._event("button: closing (no code needed)")
        elif self.entering:
            self.entering = False
            self.message = ("CANCEL", LED_OFF, now + 1.5)
            self._event("button: entry cancelled" + (" (still locked out)" if self.lockout else ""))
        else:
            self.entering, self.digits, self.started, self.message = True, [], now, None
            self._event("button: locked out, show the special code" if self.lockout
                        else "button: show the 3-number code")

    def locked_count(self, count):
        """A finger count just locked in (None = empty box, 0 = fist, "pinky")."""
        if not self.entering:
            return
        now = self.clock()
        if count == config.PINKY:
            if not self.lockout:
                self.lockout, self.digits, self.started = True, [], now
                self._save()
                self.message = ("LOCKOUT", LED_LOCKOUT, now + 1.5)
                self._event("pinky: normal code locked out, waiting for the special code")
            return
        if count not in (0, 1, 2, 3, 4, 5):
            return
        if self.digits and count == self.digits[-1]:
            return                        # still the same digit: wait for a different one
        want = self.special_code if self.lockout else self.code
        kind = "special " if self.lockout else ""
        self.digits.append(count)
        n = len(self.digits)
        if count != want[n - 1]:
            # wrong digit: the LED goes dark at once
            self.digits = []
            self.message = ("NO", LED_OFF, now + (WRONG_DARK_S if self.lockout else RESULT_S))
            if self.lockout:
                self._event(f"wrong special digit {n}: still locked out, start the special code again")
            else:
                self.entering = False
                self._event(f"wrong digit {n}: stays closed (press the button to try again)")
            return
        # right digit: the LED flashes
        self.message = (str(count), LED_FLASH, now + FLASH_S)
        self._event(f"right {kind}digit {n} of {len(want)}")
        if n < len(want):
            return
        if self.lockout:
            self.lockout, self.digits, self.started = False, [], now
            self._save()
            self.message = ("UNLOCK", LED_FLASH, now + 1.5)      # flashes like any right digit, then on
            self._event("special code: lockout over, show the normal code")
            return
        self.entering = False
        self.door = "open"
        self._save()
        self.message = ("OPEN", LED_UNLOCKED, now + UNLOCKED_S)
        self._event("right code: opening")

    def tick(self):
        if self.entering and self.clock() - self.started > self.timeout_s:
            self.entering = False
            self.message = ("TIME", LED_FAST, self.clock() + RESULT_S)
            self._event("too slow: back to closed" + (" (still locked out)" if self.lockout else ""))

    # ---------------------------------------------------------------- outputs
    def display(self):
        """-> (matrix text, LED mode)."""
        now = self.clock()
        if self.message and now < self.message[2]:
            return self.message[0], self.message[1]
        if self.entering:
            shown = " ".join("-" for _ in self.digits)        # one dash per digit entered (not the digits)
            word, led = ("LOCKOUT", LED_LOCKOUT) if self.lockout else ("CODE", LED_ON)
            return (shown + " " if shown else "") + word, led
        return ("OPEN", LED_OFF) if self.door == "open" else ("LOCKED", LED_OFF)

    @property
    def mode(self):
        if self.entering:
            return "lockout" if self.lockout else "entering"
        return self.door

    def code_length(self):
        return len(self.special_code if self.lockout else self.code)

    def time_left(self):
        return max(0.0, self.timeout_s - (self.clock() - self.started)) if self.entering else None

    def _event(self, text):
        self.events.append((time.time(), text))
        del self.events[:-20]
        print(f"[safe] {text}")
