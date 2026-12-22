"""The agent practises on this PC by itself, on tasks that code can check.

    python practice.py --now --minutes 15      practise now (it uses your mouse and keyboard)
    python practice.py --watch                 practise whenever nobody has touched the PC for 10 minutes
    python practice.py --report                how it is doing, kind by kind

With --watch it stops the moment you move the mouse or press a key, and waits until you are away again. A notice is shown for
15 seconds before it starts, so moving the mouse during a film is enough to prevent it. Esc twice or Ctrl+Alt+Esc ends it.

It works only on tasks it makes up (task_factory.PRACTICE): files in its own folder under logs/practice, pages served by this PC
in one browser tab that is closed afterwards, and Notepad if you have none open. What it learns about apps goes into the app map,
and a method is kept only when the task's code check says the result is right. The kinds used in the exam on unseen tasks
(task_factory.HELD_OUT) are never practised.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from exam import _apps_used, _exam_processes, clean_up, close_exam_tab, preflight, run_task_once
from exam_tasks import ExamServer, Task
from task_factory import PRACTICE

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "logs" / "practice"
LEARNED = ROOT / "memory"
APPS_TO_LOOK_AT = ("notepad.exe", "mspaint.exe", "calc.exe")
logger = logging.getLogger(__name__)


# --- is the PC free? ---------------------------------------------------------------------------
class _LastInput(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def seconds_idle() -> float:
    """Seconds since the last key or mouse movement on this PC."""
    info = _LastInput(ctypes.sizeof(_LastInput), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return 0.0
    return ((ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0


def busy_screen() -> str:
    """Why the screen is not free although nobody touches it, or ''."""
    state = ctypes.c_int(0)
    if ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) != 0:
        return "the state of the screen is unknown"
    return {1: "the PC is locked or shows a screen saver", 2: "something runs in full screen", 3: "a game runs in full screen",
            4: "a presentation is running"}.get(state.value, "")


def announce(seconds: int = 15) -> bool:
    """A notice on the screen before starting. False if somebody touched the PC meanwhile."""
    import tkinter as tk

    ok = [True]
    idle = seconds_idle()
    end = time.monotonic() + seconds
    root = tk.Tk()
    root.title("Practice")
    root.attributes("-topmost", True)
    root.geometry("520x120+60+60")
    text = tk.Label(root, font=("Segoe UI", 13), justify="left")
    text.pack(expand=True)

    def tick() -> None:
        nonlocal idle
        now = seconds_idle()
        if now < idle - 0.5:
            ok[0] = False
        idle = now
        left = int(end - time.monotonic())
        if not ok[0] or left < 0:
            root.destroy()
            return
        text.config(text=f"The agent starts to use this PC in {left} s.\nMove the mouse or press a key to prevent it.")
        root.after(200, tick)

    tick()
    root.mainloop()
    return ok[0]


def _stay_awake(on: bool) -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 | 0x2 if on else 0))  # only while practising


# --- what to practise, and how much ----------------------------------------------------------------
class Budget:
    """Model requests practice may use per day, so that enough are left for you."""

    def __init__(self, path: Path, per_day: int) -> None:
        self.path, self.per_day = path, per_day

    def _used(self) -> int:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return int(d["used"]) if d.get("day") == time.strftime("%Y-%m-%d") else 0
        except (OSError, ValueError, KeyError, TypeError):
            return 0

    def left(self) -> int:
        return max(0, self.per_day - self._used())

    def spend(self, n: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"day": time.strftime("%Y-%m-%d"), "used": self._used() + int(n)}), encoding="utf-8")


def history(path: Path) -> List[Dict[str, Any]]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # a line cut off by a power loss
    except OSError:
        pass
    return rows


def choose(kinds: Sequence[Task], rows: Sequence[Dict[str, Any]], rng: random.Random, last: str = "") -> Task:
    """Mostly what goes wrong most often, new kinds first, never the same kind twice in a row if there is a choice."""
    options = [t for t in kinds if t.id != last] or list(kinds)
    weights = []
    for t in options:
        mine = [r["passed"] for r in rows if r.get("task") == t.id][-8:]
        weights.append(4.0 if len(mine) < 2 else 0.4 + 4.0 * (1 - sum(mine) / len(mine)))
    return rng.choices(options, weights)[0]


def report(rows: Sequence[Dict[str, Any]]) -> str:
    if not rows:
        return "No practice yet."
    out = [f"{len(rows)} practice tasks, {sum(r['passed'] for r in rows)} solved, {sum(r.get('model_requests', 0) for r in rows)} model requests."]
    for kind in dict.fromkeys(r["task"] for r in rows):
        mine = [r for r in rows if r["task"] == kind]
        first, recent = mine[:5], mine[-5:]

        def line(part: Sequence[Dict[str, Any]]) -> str:
            secs = sorted(r["seconds"] for r in part)
            return f"{sum(r['passed'] for r in part)}/{len(part)} in {secs[len(secs) // 2]:.0f}s with {sum(r['planner_calls'] for r in part) / len(part):.1f} plans"

        out.append(f"  {kind:18s} first {line(first)}" + (f" | latest {line(recent)}" if len(mine) > 5 else ""))
    sure = [r for r in rows if r.get("verdict") == "confirmed"]
    out.append(f"The final check said 'confirmed' {len(sure)} times and was wrong {sum(not r['passed'] for r in sure)} times; "
               f"it was unsure {sum(r.get('verdict') == 'unsure' for r in rows)} times.")
    return "\n".join(out)


# --- practising -------------------------------------------------------------------------------------
def look_at_apps(drv: Any, folder: Path, stop: Callable[[], bool], apps: Sequence[str] = APPS_TO_LOOK_AT, wait: float = 6.0) -> int:
    """Open a few harmless apps nobody has open, look through their menus, close them. Needs no planner. Returns how many."""
    from explore import Explorer
    from schemas import ActionType, Decision, SafetyTier

    ex, n = Explorer(drv, drv.app_map), 0
    names = {"calc.exe": "calculatorapp.exe"}
    for exe in apps:
        before = _exam_processes()
        if stop() or names.get(exe, exe) in before.values():
            continue
        was = drv._look()
        ok, _ = drv.bridge.execute(Decision(action=ActionType.LAUNCH_APP, app_or_url=exe, safety_tier=SafetyTier.SAFE, reason="look at the app"), was)
        end = time.monotonic() + wait
        snap = drv._look()
        while ok and time.monotonic() < end and not stop() and (snap.window_title == was.window_title or len(snap.elements) < 5):
            time.sleep(0.3)
            snap = drv._look()
        if ok and snap.window_title != was.window_title and ex.wanted(snap, True):
            ex.look_around(snap, stop, seconds=20.0, most=12)
            n += 1
        clean_up(before, folder)
    return n


def practise(minutes: float, budget: Budget, leave_when_touched: bool, rng: Optional[random.Random] = None) -> str:
    """One session. Returns why it ended."""
    from browser_dom import BrowserDOMClient
    from config import AppConfig
    from decision2_driver import Decision2Driver
    from safety_gate import RunControl
    from win_bridge import WindowsBridge

    cfg, rng = AppConfig.from_env(), rng or random.Random()
    if not cfg.api_key:
        return "GEMINI_API_KEY is not set in .env"
    problems = preflight([], cfg.extension_port)
    if problems:
        return problems[0]
    kinds = [t for t in PRACTICE if not (_apps_used(t) & set(_exam_processes().values()))]
    log, folder = FOLDER / "results.jsonl", FOLDER / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    rows, why, last, silent = history(log), "time is up", "", 0
    server = ExamServer()
    dom = BrowserDOMClient(port=cfg.cdp_port, extension_port=cfg.extension_port, enabled=cfg.enable_browser_dom)
    bridge = WindowsBridge(monitor_index=cfg.monitor_index, max_frame_width=cfg.max_frame_width, jpeg_quality=cfg.jpeg_quality,
                           max_elements=cfg.max_elements, browser_dom=dom, mouse_speed="fast", exclude_apps=cfg.exclude_apps)
    _stay_awake(True)
    try:
        with RunControl(bridge) as ctl:
            touched = [False]

            def stop() -> bool:
                if leave_when_touched and ctl.should_pause():
                    touched[0] = True
                return touched[0] or ctl.should_stop()

            if cfg.explore_apps:
                drv = Decision2Driver(bridge=bridge, api_key=cfg.api_key, api_keys=list(cfg.api_keys), decision2_model=cfg.decision2_model,
                                      trajectory_log_dir="", enable_memory=False, programs=True, app_map_path=str(LEARNED / "app_map.db"))
                try:
                    drv._begin_run("look at the apps of this PC", stop, None)
                    drv.bridge.reset(None, goal="look at the apps of this PC")
                    look_at_apps(drv, folder, stop)
                finally:
                    drv.close()
            end = time.monotonic() + minutes * 60
            while time.monotonic() < end and not stop():
                if budget.left() <= 0:
                    why = "today's requests for practice are used up"
                    break
                task = choose(kinds, rows, rng, last)
                last, place = task.id, folder / f"{task.id}_{len(rows)}"
                row = run_task_once(task, place, rng.randrange(1000, 10**7), server, bridge, cfg, stop, ctl.should_pause, learned=LEARNED, practising=True)
                if row is None:
                    break
                row["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                rows.append(row)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                budget.spend(row["model_requests"])
                print(f"{'PASS' if row['passed'] else 'FAIL'} {task.id:18s} {row['seconds']:4.0f}s  {row['planner_calls']} plans  "
                      f"{row['verdict'] or row['end_reason']:10s} {row['skill']:12s} {'' if row['passed'] else row['check'][:100]}", flush=True)
                if row["passed"]:
                    shutil.rmtree(place, ignore_errors=True)  # its own test files; those of failures stay for a look
                silent = silent + 1 if not row["steps"] and not row["passed"] else 0
                if silent >= 3:
                    why = "the models gave no plans three times in a row"
                    break
            if touched[0]:
                why = "you are back"
            elif ctl.should_stop():
                why = "stopped by you"
    finally:
        _stay_awake(False)
        if why != "you are back":  # never press keys into the hands of the person who has just returned
            close_exam_tab()
        bridge.close()
        server.close()
    return why


def watch(idle_minutes: float, minutes: float, budget: Budget) -> None:
    print(f"Waiting until nobody has used the PC for {idle_minutes:g} minutes. Ctrl+C ends this.")
    said = ""
    while True:
        time.sleep(5)
        if seconds_idle() < idle_minutes * 60:
            continue
        reason = busy_screen() or ("" if budget.left() > 0 else "today's requests for practice are used up")
        if not reason:
            if not announce():
                continue
            print(time.strftime("%H:%M"), "practising")
            reason = practise(minutes, budget, leave_when_touched=True)
            print(time.strftime("%H:%M"), "ended:", reason)
            if reason == "stopped by you":
                return
            if reason not in {"you are back", "time is up"}:
                time.sleep(600)
        elif reason != said:
            print(time.strftime("%H:%M"), "not now:", reason)
        said = reason


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The agent practises on tasks that code can check")
    ap.add_argument("--now", action="store_true", help="Practise now")
    ap.add_argument("--watch", action="store_true", help="Practise whenever nobody uses the PC")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--minutes", type=float, default=20.0, help="Longest session")
    ap.add_argument("--idle", type=float, default=10.0, help="With --watch: minutes without input before it starts")
    ap.add_argument("--requests", type=int, default=200, help="Model requests practice may use per day")
    args = ap.parse_args(argv)
    budget = Budget(FOLDER / "budget.json", args.requests)
    if args.now:
        print("The agent uses your mouse, keyboard and browser. Esc twice or Ctrl+Alt+Esc stops it.")
        for i in range(8, 0, -1):
            print(f"\rStarting in {i}s (Ctrl+C to cancel) ", end="", flush=True)
            time.sleep(1)
        print()
        print("Ended:", practise(args.minutes, budget, leave_when_touched=False))
    elif args.watch:
        try:
            watch(args.idle, args.minutes, budget)
        except KeyboardInterrupt:
            pass
    print(report(history(FOLDER / "results.jsonl")))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    sys.exit(main())
