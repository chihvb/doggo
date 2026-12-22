"""Freefall-inspired ~1ms Instant Command Grammar (zero LLM call, zero latency, full safety gate)."""

from __future__ import annotations

import re
from typing import Optional

from schemas import ActionType, LiveObservation


class InstantCommandParser:
    """Matches common short desktop/browser commands locally in <1ms without calling any LLM."""

    def __init__(self) -> None:
        self._last_obs: Optional[LiveObservation] = None

    def parse(self, raw_text: str) -> Optional[LiveObservation]:
        text = (raw_text or "").strip()
        if not text:
            return None
        # Strip trailing punctuation and polite filler
        cleaned = re.sub(r"[.!?]+$", "", text).strip()
        low = re.sub(r"^(please|can you|could you|just)\s+", "", cleaned.lower()).strip()
        low = re.sub(r"\s+please$", "", low).strip()

        # Repeat last instant command ("again", "more", "a little more")
        if low in {"again", "more", "a little more", "do that again", "one more time"}:
            return self._last_obs.model_copy(deep=True) if self._last_obs is not None else None

        obs: Optional[LiveObservation] = None

        # Scrolling
        if low in {"scroll down", "down"}:
            obs = LiveObservation(screen_summary="Instant: scroll down", suggested_action=ActionType.SCROLL, scroll_delta=-450, confidence=0.99)
        elif low in {"scroll down a lot", "scroll way down", "scroll down more"}:
            obs = LiveObservation(screen_summary="Instant: scroll down fast", suggested_action=ActionType.SCROLL, scroll_delta=-1000, confidence=0.99)
        elif low in {"scroll up", "up"}:
            obs = LiveObservation(screen_summary="Instant: scroll up", suggested_action=ActionType.SCROLL, scroll_delta=450, confidence=0.99)
        elif low in {"scroll up a lot", "scroll way up", "scroll up more"}:
            obs = LiveObservation(screen_summary="Instant: scroll up fast", suggested_action=ActionType.SCROLL, scroll_delta=1000, confidence=0.99)

        # Browser & OS shortcuts
        shortcut_map = {
            "next tab": ["ctrl", "tab"],
            "previous tab": ["ctrl", "shift", "tab"],
            "prev tab": ["ctrl", "shift", "tab"],
            "new tab": ["ctrl", "t"],
            "close tab": ["ctrl", "w"],
            "reopen tab": ["ctrl", "shift", "t"],
            "go back": ["alt", "left"],
            "back": ["alt", "left"],
            "go forward": ["alt", "right"],
            "refresh": ["f5"],
            "reload": ["f5"],
            "reload page": ["f5"],
            "zoom in": ["ctrl", "="],
            "zoom out": ["ctrl", "-"],
            "reset zoom": ["ctrl", "0"],
            "undo": ["ctrl", "z"],
            "redo": ["ctrl", "y"],
            "copy": ["ctrl", "c"],
            "paste": ["ctrl", "v"],
            "cut": ["ctrl", "x"],
            "select all": ["ctrl", "a"],
            "save": ["ctrl", "s"],
            "find": ["ctrl", "f"],
            "switch window": ["alt", "tab"],
            "page down": ["page down"],
            "page up": ["page up"],
            "press enter": ["enter"],
            "hit enter": ["enter"],
            "escape": ["escape"],
        }
        if obs is None and low in shortcut_map:
            keys = shortcut_map[low]
            obs = LiveObservation(
                screen_summary=f"Instant: {'+'.join(keys)}",
                suggested_action=ActionType.HOTKEY,
                hotkey=keys,
                target_description="+".join(keys),
                confidence=0.99,
            )

        # Window management
        if obs is None and low in {"minimize all", "show desktop", "hide all windows"}:
            obs = LiveObservation(
                screen_summary="Instant: minimize all windows",
                suggested_action=ActionType.MINIMIZE_WINDOW,
                window_title_query="all",
                target_description="all",
                confidence=0.99,
            )

        # Explicit "press <keys>" (e.g. "press ctrl+shift+t")
        if obs is None:
            m_press = re.match(r"^press\s+([a-z0-9+\-\s]+)$", low)
            if m_press:
                raw_keys = re.split(r"[+\s]+", m_press.group(1).strip())
                keys = [k for k in raw_keys if k]
                if 1 <= len(keys) <= 4:
                    obs = LiveObservation(
                        screen_summary=f"Instant: press {'+'.join(keys)}",
                        suggested_action=ActionType.HOTKEY,
                        hotkey=keys,
                        target_description="+".join(keys),
                        confidence=0.98,
                    )

        # Explicit "type <text>"
        if obs is None:
            m_type = re.match(r"^type\s+(.+)$", cleaned, flags=re.IGNORECASE)
            if m_type and len(m_type.group(1).strip()) > 0:
                to_type = m_type.group(1).strip()
                obs = LiveObservation(
                    screen_summary=f"Instant: type {to_type[:30]!r}",
                    suggested_action=ActionType.TYPE,
                    text_to_type=to_type,
                    confidence=0.98,
                )

        # Explicit "open <known app>"
        if obs is None:
            app_aliases = {
                "notepad": "notepad.exe",
                "calculator": "calc.exe",
                "calc": "calc.exe",
                "paint": "mspaint.exe",
                "explorer": "explorer.exe",
                "file explorer": "explorer.exe",
                "task manager": "taskmgr.exe",
                "settings": "ms-settings:",
                "chrome": "chrome.exe",
                "edge": "msedge.exe",
            }
            m_open = re.match(r"^open\s+([a-z\s]+)$", low)
            if m_open and m_open.group(1).strip() in app_aliases:
                app_name = m_open.group(1).strip()
                obs = LiveObservation(
                    screen_summary=f"Instant: open {app_name}",
                    suggested_action=ActionType.LAUNCH_APP,
                    app_or_url=app_aliases[app_name],
                    target_description=app_name,
                    confidence=0.99,
                )

        if obs is not None:
            self._last_obs = obs.model_copy(deep=True)
        return obs
