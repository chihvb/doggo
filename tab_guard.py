"""Keeps a driver run on its own browser tab.

The first tab the run sees in a browser window, and any tab opened later, belong to the run. Tabs that were
already there belong to the user. If an action lands on one of those, the guard goes straight back, unless the
goal is about that tab. Tabs are told apart by their UIA runtime id, so equal titles do not confuse it.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, Optional, Set, Tuple

logger = logging.getLogger(__name__)

TabId = Tuple[int, ...]
_ANY_TAB_RE = re.compile(
    r"\btabs\b|\bonglets\b|\b(?:other|another|next|previous|switch|close)\b.{0,20}\btab\b|\b(?:autre|ferme\w*|change\w*)\b.{0,20}\bonglet\b",
    re.IGNORECASE,
)


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[^\W_]+", (text or "").lower()) if len(w) >= 3}


def goal_names_tab(goal: str, title: str) -> bool:
    """True when the goal names a whole part of the title, such as 'Ads Manager' in 'Ads Manager - Campaigns'."""
    if _ANY_TAB_RE.search(goal or ""):
        return True
    wanted = _words(goal)
    parts = [_words(p) for p in re.split(r"\s[-–—|·•]\s|[|·•]", title or "")]
    return any(p and p <= wanted for p in parts)


class TabGuard:
    def __init__(self, bridge: Any, goal: str) -> None:
        self._bridge = bridge
        self._goal = goal
        self._user_tabs: Dict[int, Dict[TabId, str]] = {}  # window -> tabs that existed before the run
        self._own: Dict[int, list] = {}  # window -> the run's tabs, latest last

    def _read(self) -> Optional[Tuple[int, TabId, Dict[TabId, str]]]:
        fn = getattr(self._bridge, "browser_tabs", None)
        state = fn() if callable(fn) else None
        return state if isinstance(state, tuple) and len(state) == 3 else None

    def observe(self) -> str:
        """Call after every action. "" = fine, "returned: ..." = was on a user tab and is back, "stuck: ..." = could not go back."""
        state = self._read()
        if state is None:
            return ""
        win, current, tabs = state
        if win not in self._own:
            self._user_tabs[win] = {k: v for k, v in tabs.items() if k != current}
            self._own[win] = [current]
            return ""
        own, title = self._own[win], tabs.get(current, "")
        if current not in self._user_tabs[win] or goal_names_tab(self._goal, title):
            self._user_tabs[win].pop(current, None)
            if current in own:
                own.remove(current)
            own.append(current)
            return ""
        # The title is private: it stays in the local log and is never put in the notes sent to the model.
        logger.warning("Landed on one of the user's tabs (%s); going back.", title[:60])
        for tab in reversed([t for t in own if t in tabs]):
            for _ in range(2):
                self._bridge.select_browser_tab(tab)
                time.sleep(0.15)
                back = self._read()
                if back is not None and back[1] == tab:
                    return "returned: that click opened one of the user's other tabs. Went back; stay on this page."
        return "stuck: ended up on one of the user's tabs and could not go back."

    def hide_user_tabs(self, snapshot: Any) -> None:
        """Drop the user's other tabs from the controls offered to the model."""
        own_names = set()
        hidden = set()
        for win, tabs in self._user_tabs.items():
            hidden |= {v for v in tabs.values() if v and not goal_names_tab(self._goal, v)}
        if not hidden:
            return
        state = self._read()
        if state is not None:
            own_names = {v for k, v in state[2].items() if k in self._own.get(state[0], [])}
        snapshot.elements = [
            e for e in snapshot.elements if not (e.control_type == "TabItem" and e.name in hidden and e.name not in own_names)
        ]
