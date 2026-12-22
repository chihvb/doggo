"""The running agent, as the app's window sees it: start it, talk to it, end it, and hear what it reports."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple  # noqa: F401 - Any and Tuple are in a quoted type

import app_link
from app_paths import code_dir, data_dir, is_installed


def release_held_input() -> None:
    """Key-up and button-up for what the agent may have been holding when it was ended (harmless when nothing is held)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        for vk in (0x57, 0x41, 0x53, 0x44, 0x20, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C):  # WASD, space, shift/ctrl/alt/win
            if user32.GetAsyncKeyState(vk) & 0x8000:
                user32.keybd_event(vk, 0, 0x0002, 0)
        for vk, up in ((0x01, 0x0004), (0x02, 0x0010), (0x04, 0x0040)):  # left, right, middle button
            if user32.GetAsyncKeyState(vk) & 0x8000:
                user32.mouse_event(up, 0, 0, 0, 0)
    except Exception:  # noqa: BLE001
        pass


def agent_command(args: List[str]) -> List[str]:
    if is_installed():
        return [sys.executable, "--run-agent", *args]
    return [sys.executable, str(code_dir() / "main.py"), *args]


class AgentProcess:
    """One agent at a time. `news` holds ("event", dict), ("log", line) and ("ended", exit code)."""

    def __init__(self, command=agent_command) -> None:
        self._command = command
        self._proc: Optional[subprocess.Popen] = None
        self.news: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self.log: Deque[str] = deque(maxlen=4000)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, args: List[str], env: Optional[Dict[str, str]] = None) -> None:
        """Raises OSError when it can't be started."""
        if self.running:
            return
        child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "DOGGO_WINDOW": "1",
                     **(env or {})}
        proc = subprocess.Popen(
            self._command(args), cwd=str(data_dir()), env=child_env,
            stdin=subprocess.PIPE,  # requests, and "quit": the agent can then let go of the keys and close its windows
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._proc = proc
        threading.Thread(target=self._listen, args=(proc,), name="agent_output", daemon=True).start()

    def _listen(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout or ():
            event = app_link.read(line)
            if event is not None:
                self.news.put(("event", event))
            else:
                self.log.append(line)
                self.news.put(("log", line))
        self.news.put(("ended", proc.wait()))

    def say(self, text: str) -> bool:
        """Hand over a typed request, as one line. False when he isn't there to hear it."""
        proc, line = self._proc, " ".join((text or "").split())
        if not line or proc is None or proc.poll() is not None:
            return False
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def stop(self, patience: float = 4.0) -> None:
        """Ask it to quit; end it if it has not after a few seconds, and let go of keys it may still hold. Blocks."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        self.say("quit")
        try:
            proc.wait(timeout=patience)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        release_held_input()
