"""Which route works where: per app and per file type, how often each route really moved a task forward.

A route is the channel an action used: a script, Office automation, an app's built-in controls (UIA), the
screen (clicks and typing), vision-based clicking, launching an app, or the browser tools. "Worked" means the
step made measured progress (see Decision2Driver._made_progress), not merely that it ran.

Only app families, file extensions and counts are stored: no titles, paths, text or values.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_APP_WORDS = (
    ("excel", "excel"), ("word", "word"), ("powerpoint", "powerpoint"), ("bloc-notes", "notepad"), ("notepad", "notepad"),
    ("paint", "paint"), ("explorateur", "explorer"), ("file explorer", "explorer"), ("calculatrice", "calculator"),
    ("calculator", "calculator"), ("google chrome", "browser"), ("microsoft edge", "browser"), ("firefox", "browser"),
    ("brave", "browser"), ("outlook", "outlook"), ("settings", "settings"), ("paramètres", "settings"),
)
_ROUTES = {
    "run_python": "script", "write_file": "script", "read_file": "script", "paste_image": "script",
    "office_action": "office", "uia_pattern": "uia", "launch_app": "launch",
    "ground_click": "vision", "inspect_region": "vision", "viewport_nav": "vision",
    "browser_read": "browser", "browser_batch_fill": "browser", "browser_navigate": "browser", "browser_tab": "browser",
}
_NOT_ROUTES = {"done", "cannot_do", "wait", "act_escalate_text", "focus_window", "-"}


def app_family(window_title: str) -> str:
    t = (window_title or "").lower()
    for word, key in _APP_WORDS:
        if word in t:
            return key
    return "other"


def route_of(action: str) -> Optional[str]:
    a = (action or "").strip().lower()
    if not a or a in _NOT_ROUTES:
        return None
    return _ROUTES.get(a, "screen")  # click, type, hotkey, batch_steps, scroll, drag, Decision 2 picks...


class RouteMemory:
    """Counts kept in a small JSON file (or only in memory when `path` is empty)."""

    def __init__(self, path: str = "") -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.counts: Dict[str, Dict[str, List[int]]] = {}
        if self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.counts = {k: {r: [int(v[0]), int(v[1])] for r, v in d.items()} for k, d in data.items() if isinstance(d, dict)}
            except Exception as exc:
                logger.warning("Route memory unreadable, starting fresh (%s).", type(exc).__name__)

    @staticmethod
    def keys(window_title: str, file_types: List[str]) -> List[str]:
        keys = [f"app:{app_family(window_title)}"]
        exts = sorted({e.lower() for e in file_types if e})
        if exts:
            keys.append("files:" + ",".join(exts))
        return keys

    def record(self, keys: List[str], action: str, worked: bool) -> None:
        route = route_of(action)
        if route is None:
            return
        with self._lock:
            for k in keys:
                ok_fail = self.counts.setdefault(k, {}).setdefault(route, [0, 0])
                ok_fail[0 if worked else 1] += 1
            self._save()

    def hint(self, keys: List[str], min_tries: int = 4) -> str:
        lines = []
        with self._lock:
            for k in keys:
                routes = self.counts.get(k, {})
                tried = sorted(((v[0], v[0] + v[1], r) for r, v in routes.items() if v[0] + v[1] >= min_tries), key=lambda x: (-x[0] / x[1], -x[1]))
                if tried:
                    lines.append(f"{k}: " + ", ".join(f"{r} {ok}/{n}" for ok, n, r in tried))
        if not lines:
            return ""
        return "ROUTES THAT WORKED HERE BEFORE (steps that made real progress / tries): " + " | ".join(lines)

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.counts, indent=0, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as exc:
            logger.debug("Route memory not saved (%s).", exc)
