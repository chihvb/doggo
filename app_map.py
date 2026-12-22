"""What the agent has learned about each app: which action leads where, what does nothing, and what works instead.

Every step of every run is recorded, also in runs that failed: that a click opened a dialog is a fact whatever became of the
task. The map is used in four ways, and never blindly:

- hints(): a few lines for the planner about the app in front.
- route_to(): a control that is not on this screen, but was seen behind a menu or tab: the clicks that lead there. The runner
  checks every one of them on the live screen.
- usual_result(): what a click usually does, so the runner notices sooner that it is through.
- known(): whether this app still needs a first look (explore).

Kept: names of the controls that were used or appeared (buttons, menus, tabs, fields; on web pages only menus, tabs, fields and
what was clicked), which program or site it was, and counts. Whole screens are kept as fingerprints only. Never kept: what was
typed, what fields hold, document or page titles, files, list entries. Apps the user keeps private are left out.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from browser_dom import is_chromium_window
from plan_program import ProgramStep, fold
from schemas import ScreenSnapshot, UIElement

logger = logging.getLogger(__name__)

_KEEP_ROLES = {"Button", "SplitButton", "MenuItem", "TabItem", "Edit", "ComboBox", "CheckBox", "RadioButton", "Spinner", "Menu"}
_OPENERS = {"Button", "SplitButton", "MenuItem", "TabItem", "ComboBox", "ListItem", "TreeItem"}  # controls a route may go through
_SCHEMA = """
CREATE TABLE IF NOT EXISTS screens(id INTEGER PRIMARY KEY, app TEXT, names TEXT, seen INTEGER DEFAULT 1, last REAL);
CREATE INDEX IF NOT EXISTS screens_app ON screens(app);
CREATE TABLE IF NOT EXISTS moves(
  app TEXT, screen INTEGER, do TEXT, label TEXT, role TEXT, result TEXT, reveals TEXT DEFAULT '', ok INTEGER DEFAULT 0, fail INTEGER DEFAULT 0,
  why TEXT DEFAULT '', fix TEXT DEFAULT '', last REAL, PRIMARY KEY(app, screen, do, label));
CREATE TABLE IF NOT EXISTS apps(app TEXT PRIMARY KEY, looked INTEGER DEFAULT 0, last REAL);
"""


def _exe(process_name: str) -> str:
    """'pid:123' -> 'notepad'."""
    m = re.fullmatch(r"pid:(\d+)", (process_name or "").strip())
    if m is None:
        return (process_name or "").lower().removesuffix(".exe")
    try:
        import psutil

        return psutil.Process(int(m.group(1))).name().lower().removesuffix(".exe")
    except Exception:
        return ""


_exe_cache: Dict[str, Tuple[float, str]] = {}


def app_key(snap: ScreenSnapshot) -> str:
    """The program, or for web pages the site. '' when it cannot be told."""
    title = snap.window_title or ""
    if is_chromium_window(title) or "firefox" in title.lower():
        host = (urlparse(snap.browser_url).hostname or "") if snap.browser_url else ""
        if not host:
            for e in snap.elements[:40]:  # the address bar, when the extension is not connected
                if e.control_type == "Edit" and re.search(r"address|adresse", e.name or "", re.IGNORECASE) and e.value:
                    host = urlparse(e.value if "://" in e.value else "https://" + e.value).hostname or ""
                    break
        return "web:" + host.removeprefix("www.") if host else ""
    proc = snap.process_name or ""
    hit = _exe_cache.get(proc)
    if hit is None or time.monotonic() - hit[0] > 30:
        hit = _exe_cache[proc] = (time.monotonic(), _exe(proc))
    exe = hit[1]
    if exe in {"applicationframehost", "unknown", ""}:  # store apps share one host: their window title is the app
        exe = fold(title.split(" - ")[-1])[:40]
    return exe


def keepable(el: UIElement) -> str:
    """The control's name if it belongs to the app and not to the user's content, else ''."""
    name = " ".join((el.name or "").split())
    if el.control_type not in _KEEP_ROLES or not name or len(name) > 48 or "REDACTED" in name:
        return ""
    if re.search(r"@|\\|/|://|\d{3,}|\.\w{2,4}\b", name):
        return ""  # an address, a path, a number, a file
    return name


_LISTED = {"ListItem", "TreeItem"}


def _mark(name: str) -> str:
    return hashlib.blake2b(name.encode("utf-8"), digest_size=5).hexdigest()


def list_mark(el: UIElement) -> str:
    """Entries of lists are how many apps are navigated (Windows Settings), but they may also be people or files. So only a fingerprint is
    kept: good for finding the same entry on the screen again, useless for reading what it was."""
    name = " ".join((el.name or "").split())
    return "#" + _mark(name) if name and el.control_type in _LISTED and len(name) <= 60 else ""


class AppMap:
    def __init__(self, path: str = "", private_apps: Sequence[str] = ()) -> None:
        self.path = path
        self.private = [p.strip().lower() for p in private_apps if p and p.strip()]
        self._lock = threading.RLock()
        self._last_miss: Optional[Tuple[str, int, str, str]] = None  # (app, screen, do, label) waiting for what works instead
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = self._open(path)

    @staticmethod
    def _open(path: str) -> sqlite3.Connection:
        for target in (path or ":memory:", path or ":memory:", ":memory:"):
            db = sqlite3.connect(target, check_same_thread=False, timeout=2.0)
            try:
                db.executescript(_SCHEMA)
                db.commit()
                return db
            except sqlite3.OperationalError as exc:  # busy or not writable: leave the file alone
                db.close()
                logger.warning("App map not available, using an empty one for this run (%s).", exc)
                break
            except sqlite3.DatabaseError as exc:
                db.close()
                aside = f"{path}.broken-{time.strftime('%Y%m%d_%H%M%S')}"
                logger.warning("App map damaged (%s); set aside as %s, starting a new one.", exc, aside)
                try:
                    Path(path).replace(aside)
                except OSError:
                    break
        db = sqlite3.connect(":memory:", check_same_thread=False)
        db.executescript(_SCHEMA)
        return db

    def close(self) -> None:
        with self._lock:
            try:
                self._db.commit()
                self._db.close()
            except sqlite3.Error:
                pass

    # --- screens ---
    def _hidden(self, snap: ScreenSnapshot, app: str) -> bool:
        t = f"{snap.window_title} {app}".lower()
        return not app or any(p in t for p in self.private)

    def _names(self, snap: ScreenSnapshot) -> Set[str]:
        return {n for n in (keepable(e) for e in snap.elements) if n}

    @staticmethod
    def _marks(names: Set[str]) -> Set[str]:
        """Short fingerprints of the names: enough to recognise a screen, and nothing readable is stored about it."""
        return {_mark(n) for n in names}

    def screen(self, snap: ScreenSnapshot, add: bool = False) -> Tuple[str, int]:
        """(app, screen id); id 0 when this screen is not known. Screens are told apart by which controls they show."""
        app = app_key(snap)
        if self._hidden(snap, app):
            return "", 0
        names = self._marks(self._names(snap))
        if len(names) < 4:  # hardly any buttons: such an app is usually navigated by a list
            names |= {m for m in (list_mark(e) for e in snap.elements[:40]) if m}
        if len(names) < 2:
            return app, 0
        best, best_id = 0.0, 0
        with self._lock:
            for sid, raw in self._db.execute("SELECT id, names FROM screens WHERE app=?", (app,)):
                have = set(json.loads(raw))
                j = len(names & have) / len(names | have)
                if j > best:
                    best, best_id = j, sid
            if best >= 0.7:
                if add:
                    self._db.execute("UPDATE screens SET seen=seen+1, last=? WHERE id=?", (time.time(), best_id))
                return app, best_id
            if not add:
                return app, 0
            cur = self._db.execute("INSERT INTO screens(app, names, last) VALUES(?,?,?)",
                                   (app, json.dumps(sorted(names)[:140], ensure_ascii=False), time.time()))
            return app, int(cur.lastrowid or 0)

    # --- learning ---
    def record(self, rec: Any) -> None:
        """One step (program_runner.StepRecord), from any run."""
        if rec.skipped or rec.before is None or rec.step.do not in {"click", "double_click", "right_click", "hotkey", "type"}:
            return
        try:
            self._record(rec)
        except (sqlite3.Error, ValueError) as exc:
            logger.debug("App map not updated: %s", exc)

    def _record(self, rec: Any) -> None:
        app, sid = self.screen(rec.before, add=True)
        if not app or not sid:
            return
        do, label, role = rec.step.do, "", rec.role
        if do == "hotkey":
            label = "+".join(k.lower() for k in rec.step.keys)
        else:
            el = next((e for e in rec.before.elements if e.short_label() == rec.label and e.control_type == rec.role), None)
            label = (keepable(el) or list_mark(el)) if el is not None else ""
            if not label and not rec.label and rec.step.target and do != "type":
                label = self._safe_target(rec.step.target)  # planned, but not there
        if not label or (do == "hotkey" and rec.ok and not rec.changed and not rec.proven):
            return  # a shortcut such as ctrl+s often works without any visible sign
        worked = bool(rec.ok and (rec.changed or rec.proven or do == "type"))
        result, reveals = self._result(rec) if worked else ("", "")
        why = "" if worked else "is not on this screen" if "no control" in rec.note else "nothing happens" if not rec.changed else "does not work as it should"
        with self._lock:
            row = self._db.execute("SELECT ok, fail, result, reveals FROM moves WHERE app=? AND screen=? AND do=? AND label=?",
                                   (app, sid, do, label)).fetchone()
            if row is None:
                self._db.execute("INSERT INTO moves(app,screen,do,label,role,result,reveals,ok,fail,why,last) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                 (app, sid, do, label, role, result, reveals, int(worked), int(not worked), why, time.time()))
            else:
                ok, fail, old_result, old_reveals = row
                if worked and old_result and result and result != old_result and ok <= 1:
                    old_result, old_reveals = result, reveals  # seen once each way: believe the latest
                self._db.execute(
                    "UPDATE moves SET ok=?, fail=?, result=?, reveals=?, why=?, last=? WHERE app=? AND screen=? AND do=? AND label=?",
                    (ok + worked, fail + (not worked), old_result or result, old_reveals or reveals, why or "", time.time(), app, sid, do, label))
            if worked and self._last_miss is not None and self._last_miss[0] == app and self._last_miss[1:] != (sid, do, label):
                # The first thing that worked after a failure on the same screen is what to do instead.
                m_app, m_sid, m_do, m_label = self._last_miss
                if m_sid == sid and not label.startswith("#"):
                    self._db.execute("UPDATE moves SET fix=? WHERE app=? AND screen=? AND do=? AND label=?",
                                     (f"{do} '{label}'", m_app, m_sid, m_do, m_label))
                self._last_miss = None
            if not worked:
                self._last_miss = (app, sid, do, label)
            self._db.execute("INSERT INTO apps(app, last) VALUES(?,?) ON CONFLICT(app) DO UPDATE SET last=excluded.last", (app, time.time()))
            self._db.commit()

    @staticmethod
    def _safe_target(target: str) -> str:
        name = " ".join(target.split(" | ")[0].split())
        return name if name and len(name) <= 48 and not re.search(r"@|\\|/|\d{3,}|\.\w{2,4}\b", name) else ""

    def _result(self, rec: Any) -> Tuple[str, str]:
        """What the step did, in words that hold no content (the dialog, the app, the controls that appeared), and those controls as a list."""
        b, a = rec.before, rec.after
        if a is None:
            return "", ""
        app_after, _ = self.screen(a, add=True)
        old = self._names(b)
        web = app_after.startswith("web:")  # on web pages a button may carry a person's name, so only menus, tabs and fields count
        new = [n for n in dict.fromkeys(keepable(e) for e in a.elements if not web or e.control_type not in {"Button", "SplitButton"})
               if n and n not in old]
        parts = []
        if a.modal_dialog_title and a.modal_dialog_title != b.modal_dialog_title and self._safe_target(a.modal_dialog_title):
            parts.append(f"opens the dialog '{self._safe_target(a.modal_dialog_title)}'")
        if app_after and app_after != app_key(b):
            parts.append(f"goes to {app_after}")
        if new:
            parts.append("shows " + ", ".join(new[:8]))
        return "; ".join(parts)[:220], json.dumps(new[:80], ensure_ascii=False) if new else ""

    # --- using ---
    def _steady(self, sid_app: Tuple[str, int]) -> List[Tuple[Any, ...]]:
        app, sid = sid_app
        with self._lock:
            return self._db.execute("SELECT do, label, role, result, ok, fail, why, fix FROM moves WHERE app=? AND screen=? ORDER BY last DESC",
                                    (app, sid)).fetchall()

    def usual_result(self, snap: Optional[ScreenSnapshot], step: ProgramStep, label: str) -> str:
        """An expectation for a step the plan gave none for, when the same step did the same thing at least twice here."""
        if snap is None or not label or step.do not in {"click", "double_click"}:
            return ""
        try:
            for do, lab, _role, result, ok, fail, *_ in self._steady(self.screen(snap)):
                if do == step.do and lab == label and ok >= 2 and fail == 0:
                    m = re.search(r"shows ([^,;]+)", result)
                    return f"shows:{m.group(1).strip()}" if m else ""
        except sqlite3.Error:
            pass
        return ""

    def route_to(self, snap: ScreenSnapshot, names: Sequence[str], max_len: int = 3) -> List[ProgramStep]:
        """Clicks that led to a screen with one of these controls, starting here. [] when none is known well enough."""
        wanted = {fold(n) for n in names if n}
        app = app_key(snap)
        if self._hidden(snap, app) or not wanted:
            return []
        here = {fold(n) for n in self._names(snap)}
        listed = {list_mark(e): e.name for e in snap.elements if e.control_type in _LISTED}
        try:
            with self._lock:
                rows = self._db.execute(
                    "SELECT label, role, reveals, ok FROM moves WHERE app=? AND do='click' AND ok>=1 AND fail*3<=ok AND reveals<>'' ORDER BY ok DESC",
                    (app,)).fetchall()
        except sqlite3.Error:
            return []
        clicks = [(label, role, {fold(n) for n in json.loads(reveals)}) for label, role, reveals, _ in rows if role in _OPENERS]
        # Backwards from the wanted control: what shows it, what shows that, ... until something that is on the screen now.
        queue: deque = deque([(wanted, [])])
        tried: Set[str] = set()
        while queue:
            need, path = queue.popleft()
            for label, role, shows in clicks:
                key = label if label.startswith("#") else fold(label)
                if key in tried or key in wanted or not (need & shows):
                    continue
                tried.add(key)
                if label.startswith("#"):
                    way = [ProgramStep(do="click", target=listed.get(label, ""), role=role)] + path
                    if label in listed and self._harmless(way, snap):
                        return way
                    continue  # that entry is not on this screen, and its name was never kept
                way = [ProgramStep(do="click", target=label, role=role)] + path
                if key in here:
                    return way if self._harmless(way, snap) else []
                if len(way) < max_len:
                    queue.append(({key}, way))
        return []

    @staticmethod
    def _harmless(path: Sequence[ProgramStep], snap: ScreenSnapshot) -> bool:
        from program_runner import is_final

        return bool(path) and not any(is_final(s, None, snap) for s in path)

    def hints(self, snap: ScreenSnapshot, goal: str, limit: int = 900) -> str:
        """What is known about the screen in front, the parts nearest to the goal first."""
        app, sid = self.screen(snap)
        if not app:
            return ""
        want = {w for w in re.findall(r"\w{4,}", fold(goal))}

        def near(text: str) -> int:
            return len(want & set(re.findall(r"\w{4,}", fold(text))))

        listed = {list_mark(e): e.name for e in snap.elements if e.control_type in _LISTED}
        good: List[Tuple[int, int, str]] = []
        bad: List[Tuple[int, int, str]] = []
        try:
            for do, label, role, result, ok, fail, why, fix in self._steady((app, sid)) if sid else []:
                if label.startswith("#"):
                    if label not in listed:
                        continue
                    label = listed[label]
                if ok > fail and result:
                    good.append((near(label + " " + result), ok, f"- {do} '{label}' {result} ({ok} of {ok + fail} times)"))
                elif fail >= 1 and fail >= ok:
                    bad.append((near(label), fail, f"- {do} '{label}': {why} ({fail} of {ok + fail} times)" + (f"; what worked instead: {fix}" if fix else "")))
            elsewhere: List[Tuple[int, int, str]] = []
            with self._lock:
                rows = self._db.execute(
                    "SELECT label, role, result, ok FROM moves WHERE app=? AND screen<>? AND do='click' AND ok>fail AND result<>'' ORDER BY ok DESC LIMIT 60",
                    (app, sid)).fetchall()
            for label, role, result, ok in rows:
                if not label.startswith("#") and near(label + " " + result):
                    elsewhere.append((near(label + " " + result), ok, f"- on another screen of this app: click '{label}' {result}"))
        except sqlite3.Error:
            return ""
        lines = [t for _, _, t in sorted(good, reverse=True)[:7]] + [t for _, _, t in sorted(bad, reverse=True)[:5]] + \
                [t for _, _, t in sorted(elsewhere, reverse=True)[:4]]
        out = ""
        for ln in lines:
            if len(out) + len(ln) > limit:
                break
            out += "\n" + ln[:240]
        return f"KNOWN HERE (measured on this PC in {app}; check it on the screen):{out}" if out else ""

    def known(self, snap: ScreenSnapshot) -> bool:
        """False for an app nobody has looked around in yet. Apps that must not be remembered count as known."""
        app = app_key(snap)
        if self._hidden(snap, app):
            return True
        with self._lock:
            row = self._db.execute("SELECT looked FROM apps WHERE app=?", (app,)).fetchone()
            moves = self._db.execute("SELECT COUNT(*) FROM moves WHERE app=? AND ok>0", (app,)).fetchone()[0]
        return bool(row and row[0]) or moves >= 12

    def mark_looked(self, app: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO apps(app, looked, last) VALUES(?,1,?) ON CONFLICT(app) DO UPDATE SET looked=1, last=excluded.last",
                             (app, time.time()))
            self._db.commit()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {t: self._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("apps", "screens", "moves")}
