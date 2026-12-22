"""A short, safe look around in an app the agent does not know yet.

It opens the app's menus and tabs one after the other, notes in the app map what each one shows, and closes them again. The
planner needs some seconds for its first plan anyway, and that time is used, so the look costs the task nothing.

Only menus and tabs are touched, only in windows the task opened itself, never in browsers, dialogs, drawings or games, and
nothing whose name sounds like sending, buying, deleting or closing. It stops at once when the plan is ready, when the user
says stop, or when something does not close again.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, List, Optional, Set

from app_map import AppMap, app_key, keepable
from browser_dom import is_chromium_window
from plan_program import ProgramStep, fold
from program_runner import StepRecord, is_final
from schemas import ActionType, Decision, SafetyTier, ScreenSnapshot, UIElement, snapshots_differ

logger = logging.getLogger(__name__)

_LEAVE_RE = re.compile(
    r"(?<!\w)(?:close|fermer|exit|quit\w*|delete|supprimer|remove|sign|log|connexion|deconnexion|new|nouveau|nouvel|nouvelle|add|ajouter|print|imprimer|"
    r"share|partager|record|enregistre\w*|call|appel\w*|reset|restart|minimi\w*|maximi\w*|reduire|agrandir|restaurer|system|systeme)(?!\w)")
_MORE_RE = re.compile(r"(?<!\w)(?:more|plus|options|menu|file|fichier|edit\w*|modifi\w*|view|affichage|afficher|insert\w*|format|tools|outils|help|aide)(?!\w)")


class Explorer:
    def __init__(self, drv: Any, app_map: AppMap, on_record: Optional[Callable[[StepRecord], None]] = None) -> None:
        self.drv, self.map = drv, app_map
        self.on_record = on_record or app_map.record

    def wanted(self, snap: ScreenSnapshot, own_window: bool) -> bool:
        title = snap.window_title or ""
        return bool(
            own_window and not snap.modal_dialog_title and snap.surface_kind in {"desktop_uia", ""} and len(snap.elements) >= 5
            and not is_chromium_window(title) and "firefox" not in title.lower() and not self.map.known(snap) and self.openers(snap))

    @staticmethod
    def openers(snap: ScreenSnapshot) -> List[UIElement]:
        """Menus first, then tabs: controls that only show something."""
        out: List[UIElement] = []
        tabs = [e for e in snap.elements if e.control_type == "TabItem"]
        can_return = any(e.is_selected for e in tabs)  # else the first tab could not be found again
        for e in snap.elements:
            name = keepable(e)
            low = fold(name)
            if not name or not e.is_enabled or _LEAVE_RE.search(low) or is_final(ProgramStep(do="click", target=name), e, snap):
                continue
            if e.control_type == "MenuItem" or (e.control_type in {"Button", "SplitButton"} and _MORE_RE.search(low) and len(low) <= 24):
                out.append(e)
            elif e.control_type == "TabItem" and can_return and not e.is_selected:
                out.append(e)
        return sorted(out, key=lambda e: e.control_type == "TabItem")

    def look_around(self, snap: ScreenSnapshot, stop: Callable[[], bool], seconds: float = 9.0, most: int = 8) -> int:
        """Open and close up to `most` menus and tabs. Returns how many were looked at; the screen is left as it was."""
        end = time.monotonic() + seconds
        app = app_key(snap)
        start_tab = next((e for e in snap.elements if e.control_type == "TabItem" and e.is_selected), None)
        base = self._names(snap)
        looked, on_tab, clean = 0, False, True
        todo = self.openers(snap)[:most]
        for el in todo:
            if stop() or time.monotonic() > end or self.drv.bridge.halt:
                break
            now = next((e for e in snap.elements if e.short_label() == el.short_label() and e.control_type == el.control_type), None)
            if now is None:
                continue
            ok, note = self.drv.bridge.execute(
                Decision(action=ActionType.CLICK, target_element_id=now.id, target_label=now.short_label(), safety_tier=SafetyTier.SAFE, reason="first look"), snap)
            if not ok:
                logger.info("First look: %s was not opened (%s).", el.short_label(), str(note)[:80])
                continue
            self.drv.bridge.wait_for_change(0.45, 0.045, 0.06)
            after = self.drv._look()
            self.on_record(StepRecord(ProgramStep(do="click", target=now.short_label(), role=now.control_type), True, str(note), now.short_label(),
                                      now.control_type, snapshots_differ(snap, after), False, snap, after, source="explore"))
            looked += 1
            if el.control_type == "TabItem":
                on_tab, snap = True, after
                continue
            snap = self._close(snap, after, base)
            if snap is None:
                clean = False
                logger.warning("First look stopped: %s did not close again.", el.short_label())
                break
        if on_tab and start_tab is not None and snap is not None:
            back = next((e for e in snap.elements if e.control_type == "TabItem" and e.short_label() == start_tab.short_label()), None)
            if back is not None:
                self.drv.bridge.execute(Decision(action=ActionType.CLICK, target_element_id=back.id, target_label=back.short_label(),
                                                 safety_tier=SafetyTier.SAFE, reason="first look: back"), snap)
        if app and (looked >= len(todo) or not clean or looked >= 3):
            self.map.mark_looked(app)
        if looked:
            logger.warning("First look at %s: %d menus and tabs noted.", app, looked)
        return looked

    @staticmethod
    def _names(snap: ScreenSnapshot) -> Set[str]:
        return {f"{e.control_type}|{e.short_label()}" for e in snap.elements}

    def _close(self, before: ScreenSnapshot, after: ScreenSnapshot, base: Set[str]) -> Optional[ScreenSnapshot]:
        """Escape until the screen shows its old controls again; None if it does not within three tries."""
        snap = after
        for _ in range(3):
            if self._closed(snap, before, base):
                return snap
            self.drv.bridge.execute(Decision(action=ActionType.HOTKEY, hotkey=["esc"], safety_tier=SafetyTier.SAFE, reason="first look: close"), snap)
            self.drv.bridge.wait_for_change(0.35, 0.045, 0.06)
            snap = self.drv._look()
        return snap if self._closed(snap, before, base) else None

    def _closed(self, snap: ScreenSnapshot, before: ScreenSnapshot, base: Set[str]) -> bool:
        """Nothing is shown that was not there before (an open menu may add only a few names to a hundred)."""
        names = self._names(snap)
        return (len(names - base) <= 1 and len(names & base) >= 0.7 * len(base) and snap.window_title == before.window_title
                and not snap.modal_dialog_title)
