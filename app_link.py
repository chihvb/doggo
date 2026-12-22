"""What the running agent tells the app's window: one line of JSON per event, among its other output.

The window starts the agent with DOGGO_WINDOW=1. Started any other way, nothing is sent.
Events: state, said (the dog), heard (the person), paused, recording, ask (he needs a yes or no), answered (no longer), ready, problem.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

from app_paths import APP_NAME

MARK = "\x1edoggo "
_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("DOGGO_WINDOW") == "1"


def tell(event: str, **data: Any) -> None:
    if not enabled():
        return
    try:
        line = MARK + json.dumps({"event": event, **data}, ensure_ascii=True) + "\n"
        with _lock:
            sys.stdout.write(line)
            sys.stdout.flush()
    except Exception:  # noqa: BLE001 - the window is gone; the agent goes on
        pass


def step_aside(x: int, y: int) -> bool:
    """The agent is about to click at (x, y). If the app's window is there, it goes to the taskbar first: the agent never
    sees that window (it is left out of his pictures), and must not press the buttons that approve his own actions."""
    if not enabled() or sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    window = user32.FindWindowW("TkTopLevel", APP_NAME)

    def in_the_way() -> bool:
        return user32.GetAncestor(user32.WindowFromPoint(wintypes.POINT(int(x), int(y))), 2) == window

    if not window or not in_the_way():
        return False
    user32.ShowWindowAsync(window, 7)  # SW_SHOWMINNOACTIVE
    end = time.monotonic() + 0.5
    while in_the_way() and time.monotonic() < end:
        time.sleep(0.01)
    return True


def read(line: str) -> Optional[Dict[str, Any]]:
    """The event in a line of output, or None for an ordinary line."""
    at = line.find(MARK)
    if at < 0:
        return None
    try:
        data = json.loads(line[at + len(MARK):])
    except ValueError:
        return None
    return data if isinstance(data, dict) and "event" in data else None
