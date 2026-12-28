"""The software stop, kept until a person clears it.

A stop has to outlive the agent that caused it: kept only in memory it would be gone as soon as the MCP client restarts
the server, which an agent can do by itself. So on hardware the latch is a small file in the user's home folder, one per
robot id, looked at before every goal the arm is sent. Any process that creates the file stops the arm within a control
cycle; only this script, run by a person at a terminal, removes it. In simulation there is no file and the latch ends
with the process.

    .venv\\Scripts\\python.exe stop_latch.py status
    .venv\\Scripts\\python.exe stop_latch.py stop     # stops the arm from any terminal, whatever is driving it
    .venv\\Scripts\\python.exe stop_latch.py reset    # a person, after looking at the arm

This is not an emergency stop: the servos stay powered and keep holding, and nothing here works once the USB link is
gone. Keep a switch that cuts the arm's power within reach.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROBOT_ID = "exp23_follower"
STATE_DIR = Path.home() / ".artist-agent"
HOW_TO_RESET = ("Only a person may clear it, after looking at the arm: ask them to run `python stop_latch.py reset` in the "
                "artist-agent folder. Do not run it or delete its file yourself")


class StopLatch:
    """path=None keeps the latch in this process only (simulation, tests)."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self._why: str | None = None
        self._saved = False

    @classmethod
    def for_robot(cls, robot_id: str) -> "StopLatch":
        return cls(STATE_DIR / f"{robot_id}.stop.json")

    def set(self, why: str) -> str | None:
        """Latch; the first reason stands. Returns a problem when the file could not be written: the stop then holds in
        this process only, and a restart would lose it."""
        stamped = f"{why} ({time.strftime('%Y-%m-%d %H:%M:%S')})"
        if self.reason is None:
            self._why = stamped  # before the file, so that a running motion sees it at once
        if self.path is None:
            return None
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "x", encoding="utf-8") as f:
                    json.dump(dict(why=self._why or stamped, pid=os.getpid()), f)
            except OSError as e:
                if not self.path.exists():  # else: already stopped, here or by another process
                    return f"the stop could not be saved ({e}): it holds until this server ends"
            self._saved = True
        return None

    @property
    def reason(self) -> str | None:
        """Why the arm is stopped, or None. A stop file that cannot be read counts as a stop."""
        if self.path is None:
            return self._why
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            with self._lock:
                if self._saved:  # it was there: a person cleared it
                    self._why, self._saved = None, False
                return self._why
        except (OSError, UnicodeDecodeError) as e:
            return f"the stop file {self.path} cannot be read ({e})"
        try:
            return str(json.loads(text)["why"])
        except (ValueError, KeyError, TypeError):
            return f"the stop file {self.path} is there without a readable reason"

    def clear(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("status", "stop", "reset"))
    ap.add_argument("--robot-id", default=ROBOT_ID)
    args = ap.parse_args()
    latch = StopLatch.for_robot(args.robot_id)
    if args.action == "stop":
        problem = latch.set("a person stopped it from a terminal")
        print(problem or f"stopped: {latch.reason}")
        return 1 if problem else 0
    reason = latch.reason
    print(f"{args.robot_id}: " + (f"stopped: {reason}" if reason else "not stopped"))
    if args.action == "status" or reason is None:
        return 0
    if not sys.stdin.isatty():
        print("left as it is: a person has to clear it, typing at a terminal")
        return 1
    print("\nBefore clearing it, look at the arm: nothing and nobody touches it, what it holds is supported, and you can\n"
          "cut its power. It does not move when the stop is cleared, but the next command may move it.")
    try:
        answer = input('Type "reset" to clear the stop: ')
    except EOFError:
        answer = ""
    if answer.strip().lower() != "reset":
        print("left as it is")
        return 1
    latch.clear()
    print("cleared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
