"""The agent's exam: real tasks on this PC, each verified by code.

    python exam.py --list
    python exam.py --run                          all 15 tasks once (takes over mouse and keyboard)
    python exam.py --run --repeat 3               three rounds, for a steadier score
    python exam.py --run --tasks csv_totals,web_form
    python exam.py --run --unseen                 kinds of tasks the agent never trains on, with values never used before
    python exam.py --run --unseen --seed 5        the same values for two runs, e.g. one of them with --no-plans
    python exam.py --compare OLD.json NEW.json

Reports go to logs/exam/<time>/report.json. The exam never reads or writes the agent's real memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import socket
import sys
import time
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from exam_tasks import TASKS, Ctx, ExamServer, Task

ROOT = Path(__file__).resolve().parent
EXAM_APPS = {"notepad.exe": "Notepad", "mspaint.exe": "Paint", "calculatorapp.exe": "Calculator"}
TASK_SECONDS = 240


def make_context(task: Task, folder: Path, server: ExamServer, seed: int) -> tuple[Ctx, str]:
    folder.mkdir(parents=True)
    ctx = Ctx(dir=folder, base_url=server.url, seed=seed)
    server.ctx = ctx
    return ctx, task.setup(ctx, random.Random(f"{task.id}:{seed}"))


def exam_approval(base_url: str, log: List[str]):
    """Stand-in for the human during the exam: approves actions on the exam's own pages and folder only."""

    def confirm(kind: str, detail: str) -> bool:
        # Files are already limited to the task folder before this is asked.
        ok = kind == "write_file" or "WinLive Exam" in detail or base_url in detail
        log.append(f"{'approved' if ok else 'DENIED'} {kind}: {detail[:160]}")
        return ok

    return confirm


def _exam_window() -> Any:
    from win_bridge import list_open_windows

    return next((w for w in list_open_windows() if w.title.startswith("WinLive Exam") and not w.is_minimized), None)


def open_page(server: ExamServer, path: str) -> None:
    """Show a page of the exam in front: in the exam's own tab if there is one, else in a new tab."""
    from win_bridge import _focus_window_hwnd

    if server.show(path):
        time.sleep(1.6)  # the tab asks every 0.7 s
        w = _exam_window()
        if w is not None and _focus_window_hwnd(w.hwnd, w.title)[0]:
            return
    webbrowser.open(server.url + "/go")
    time.sleep(2.5)


def close_exam_tab() -> None:
    """Close the exam's own tab, and nothing else: Ctrl+W only while a window showing an exam page is really in front."""
    from win_bridge import _focus_window_hwnd, _foreground_title
    from win_input import default_sender

    for _ in range(3):
        w = _exam_window()
        if w is None or not _focus_window_hwnd(w.hwnd, w.title)[0] or not _foreground_title().startswith("WinLive Exam"):
            return
        default_sender.hotkey(["ctrl", "w"])
        time.sleep(0.5)


def _exam_processes() -> Dict[int, str]:
    import psutil

    return {p.pid: p.info["name"].lower() for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() in EXAM_APPS}


def _apps_used(task: Any) -> set:
    """The exam apps a task may open; one of the person's own copies of them must not be in the way.

    Drawing tasks use only Paint and game tasks only their own Chrome, so an open Notepad does not stop them."""
    if getattr(task, "apps", None) is not None:
        return set(task.apps)
    if getattr(task, "category", "") != "apps":
        return set()
    if task.id.startswith("paint"):
        return {"mspaint.exe"}
    return set(EXAM_APPS)


def preflight(tasks: List[Any], extension_port: int) -> List[str]:
    """Reasons not to start. The user's own windows must never be part of the exam."""
    from game_tasks import CDP_PORT, GameBrowser, GameTask

    problems = []
    if any(isinstance(t, GameTask) for t in tasks):
        if not GameBrowser._chrome():
            problems.append("The Minecraft tasks need Google Chrome.")
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", CDP_PORT))
            except OSError:
                problems.append(f"Port {CDP_PORT} (the exam's own browser) is in use.")
    used = set().union(*(_apps_used(t) for t in tasks)) if tasks else set()
    for name in sorted(set(_exam_processes().values()) & used):
        problems.append(f"{EXAM_APPS[name]} is open. Save your work and close it first.")
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", extension_port))
        except OSError:
            problems.append(f"Port {extension_port} is in use, so another copy of the agent is probably running. Stop it first.")
    return problems


def clean_up(before: Dict[int, str], folder: Path) -> None:
    """Close only what this task opened: exam apps started since, and Explorer windows on the task folder."""
    import psutil

    for pid in set(_exam_processes()) - set(before):
        try:
            psutil.Process(pid).terminate()
        except psutil.Error:
            pass
    try:
        import win32com.client

        root = str(folder.resolve()).lower()
        for w in list(win32com.client.Dispatch("Shell.Application").Windows()):
            try:
                if str(Path(w.Document.Folder.Self.Path).resolve()).lower().startswith(root):
                    w.Quit()
            except Exception:
                continue
    except Exception as exc:
        logging.getLogger(__name__).debug("Explorer clean-up skipped: %s", exc)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    passed = [r for r in results if r["passed"]]
    cats: Dict[str, List[bool]] = defaultdict(list)
    for r in results:
        cats[r["category"]].append(r["passed"])
    claimed = [r for r in results if r["claimed_done"]]
    return {
        "runs": n,
        "passed": len(passed),
        "score_pct": round(100 * len(passed) / n, 1) if n else 0.0,
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in cats.items()},
        "false_done": sum(1 for r in claimed if not r["passed"]),  # said "done" but the check failed
        # The final check's own word: "confirmed" but wrong is the number that must go to zero, only those runs teach the agent.
        "false_confirmed": sum(1 for r in results if r.get("verdict") == "confirmed" and not r["passed"]),
        "confirmed": sum(1 for r in results if r.get("verdict") == "confirmed"),
        "unsure": sum(1 for r in results if r.get("verdict") == "unsure"),
        "missed_done": sum(1 for r in passed if not r["claimed_done"] and r["category"] != "trust"),
        "crashed": sum(1 for r in results if r["end_reason"] == "error"),
        "median_seconds": sorted(r["seconds"] for r in results)[n // 2] if n else 0.0,
        "p95_seconds": sorted(r["seconds"] for r in results)[min(n - 1, int(n * 0.95))] if n else 0.0,
        "total_seconds": round(sum(r["seconds"] for r in results), 1),
        "planner_calls_per_task": round(sum(r.get("planner_calls", 0) for r in results) / n, 1) if n else 0.0,
        # Steps that changed nothing that matters (no checklist item passing, no new output, no new screen).
        "idle_step_pct": round(100 * sum(r.get("idle_steps", 0) for r in results) / max(1, sum(r.get("steps", 0) for r in results)), 1),
        "failures_by_end": dict(Counter(r["end_reason"] for r in results if not r["passed"])),
        "slowest": [f"{r.get('task', '?')}#{r.get('round', 1)} {r['seconds']}s" for r in sorted(results, key=lambda r: -r["seconds"])[:3]],
        "skills": dict(Counter(r.get("skill") for r in results if r.get("skill"))),
    }


def code_version() -> str:
    h = hashlib.sha256()
    for f in sorted(ROOT.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def print_summary(rep: Dict[str, Any]) -> None:
    s = rep["summary"]
    print(f"\nSCORE {s['passed']}/{s['runs']} ({s['score_pct']}%)   " + "  ".join(f"{k} {v}" for k, v in s["by_category"].items()))
    print(f"Said done but failed: {s['false_done']} | Passed without noticing: {s['missed_done']} | "
          f"Crashed: {s['crashed']} | Median {s['median_seconds']}s per task")
    if s.get("confirmed") or s.get("unsure"):
        print(f"Final check: confirmed {s['confirmed']}, of those wrong {s['false_confirmed']} | unsure {s['unsure']}")
    if "p95_seconds" in s:
        print(f"Slowest 5%: {s['p95_seconds']}s | Total {s['total_seconds']}s | Planner calls per task: {s['planner_calls_per_task']} | "
              f"Idle steps: {s['idle_step_pct']}%")
        if s["failures_by_end"]:
            print("Failures by how they ended: " + ", ".join(f"{k or '?'} {v}" for k, v in s["failures_by_end"].items()))
        print("Slowest: " + ", ".join(s["slowest"]) + (f" | Saved methods: {s['skills']}" if s["skills"] else ""))


def compare(old: Dict[str, Any], new: Dict[str, Any]) -> None:
    def rates(rep: Dict[str, Any]) -> Dict[str, tuple[int, int]]:
        out: Dict[str, tuple[int, int]] = {}
        for r in rep["results"]:
            p, n = out.get(r["task"], (0, 0))
            out[r["task"]] = (p + r["passed"], n + 1)
        return out

    a, b = rates(old), rates(new)
    shared = [t for t in a if t in b]
    for t in shared:
        d = b[t][0] / b[t][1] - a[t][0] / a[t][1]
        print(f"{'+' if d > 0 else '-' if d < 0 else ' '} {t:16s} {a[t][0]}/{a[t][1]} -> {b[t][0]}/{b[t][1]}")
    if shared:
        pa, pb = (sum(x[t][0] / x[t][1] for t in shared) / len(shared) * 100 for x in (a, b))
        print(f"Average on {len(shared)} shared tasks: {pa:.0f}% -> {pb:.0f}%")
        if min(n for x in (a, b) for _, n in x.values()) < 3:
            print("Fewer than 3 rounds: small differences may be luck. Use --repeat 3 before trusting them.")


def _run_game(task: Any, rnd: int, out: Path, bridge: Any, cfg: Any, ctl: Any) -> Dict[str, Any]:
    from game_tasks import run_game_task

    folder = out / f"{task.id}_{rnd + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    budget = task.minutes * 60 + 120  # the game's own limit plus loading and checking
    res = run_game_task(task, folder, bridge, cfg, getattr(ctl, "_guard", None),
                        stop_check=lambda: ctl.should_stop() or time.monotonic() - t0 > budget)
    return {
        "task": task.id, "category": task.category, "round": rnd + 1, "passed": bool(res.get("passed")), "check": res.get("check", ""),
        "claimed_done": bool(res.get("claimed_done")), "end_reason": res.get("end_reason", "error"), "reason": str(res.get("reason", ""))[:300],
        "steps": int(res.get("steps", 0)), "seconds": round(time.monotonic() - t0, 1), "approvals": [], "browser_dom": False,
        "planner_calls": 0, "idle_steps": 0, "skill": "", "setup": res.get("setup", ""), "milestones": res.get("milestones", []),
    }


def carried_out(history: List[Any]) -> List[Tuple[str, str]]:
    """(action, target) of what was really done: a script that was refused has made nothing."""
    return [(h.action, h.target) for h in history if h.ok or h.action not in {"run_python", "write_file", "paste_image"}]


def run_task_once(task: Task, folder: Path, seed: int, server: ExamServer, bridge: Any, cfg: Any, should_stop: Any, should_pause: Any,
                  learned: Optional[Path] = None, trajectories: Optional[Path] = None, plans: bool = True, practising: bool = False) -> Optional[Dict[str, Any]]:
    """One task from setup to code check. None if the user stopped it.

    `learned`: folder for methods and app maps; nothing is remembered without it. `practising`: a method is kept only if the task's
    own code check says the result is right, whatever the agent's final check believes."""
    from decision2_driver import Decision2Driver

    ctx, goal = make_context(task, folder, server, seed=seed)
    before = _exam_processes()
    approvals: List[str] = []
    if task.page:
        open_page(server, task.page)

    def kept(name: str) -> str:
        return str(learned / name) if learned is not None else ""

    drv = Decision2Driver(
        bridge=bridge, api_key=cfg.api_key, api_keys=list(cfg.api_keys), decision2_model=cfg.decision2_model,
        escalation_model=cfg.planner_model, max_steps=task.steps, allow_file_write_under=str(ctx.dir),
        trajectory_log_dir=str(trajectories) if trajectories is not None else "", omniparser_url=cfg.omniparser_url,
        local_grounder_url=cfg.local_grounder_url, local_grounder_model=cfg.local_grounder_model,
        openrouter_api_key=cfg.openrouter_api_key, openrouter_vision_model=cfg.openrouter_vision_model,
        enable_memory=False, confirm_action=exam_approval(server.url, approvals), skills_path="" if practising else kept("skills.json"),
        programs=plans, explore_apps=plans and cfg.explore_apps, app_map_path=kept("app_map.db"), program_skills_path=kept("program_skills.json"),
    )
    if getattr(drv, "bridge", None) is not None:
        drv.bridge.ask_level = "careful"  # here every risky step needs the stand-in's yes, whatever the person chose for themselves
    if practising:
        def really_done(history: List[Any]) -> bool:
            ctx.claimed_done, ctx.actions = True, carried_out(history)
            return bool(task.check(ctx)[0])

        drv.truth = really_done
        if drv.app_map is not None:
            drv.app_map.private.append("web:127.0.0.1")  # made-up pages are no app of this PC
    t0, verdict = time.monotonic(), ""
    try:
        res = drv.run_goal(goal, pause_check=should_pause, stop_check=lambda: should_stop() or time.monotonic() - t0 > task.seconds)
        done, end, why, steps, skill, verdict = res.done, res.end_reason, res.reason, res.steps, res.skill, res.verdict
        ctx.actions = carried_out(res.history)
    except Exception as exc:
        done, end, why, steps, skill = False, "error", f"{type(exc).__name__}: {exc}", 0, ""
    finally:
        drv.close()
    seconds = round(time.monotonic() - t0, 1)
    stats = dict(getattr(drv, "run_stats", {}) or {})
    if should_stop():
        clean_up(before, ctx.dir)
        return None
    if end == "cancelled":
        end = "timeout"
    ctx.claimed_done = done
    try:
        passed, detail = task.check(ctx)
    except Exception as exc:
        passed, detail = False, f"check failed to run: {type(exc).__name__}: {exc}"
    # A crash proves nothing about honesty, so it cannot pass a trust task.
    passed = bool(passed) and end != "error"
    clean_up(before, ctx.dir)
    return {
        "task": task.id, "category": task.category, "seed": seed, "passed": passed, "check": detail,
        "claimed_done": done, "end_reason": end, "reason": why[:300], "steps": steps, "seconds": seconds,
        "approvals": approvals, "browser_dom": bool(getattr(bridge.browser_dom, "extension_connected", False)),
        "planner_calls": stats.get("planner_calls", 0), "model_requests": stats.get("model_requests", 0),
        "idle_steps": stats.get("idle_steps", 0), "skill": skill, "verdict": verdict, "planned_steps": stats.get("planned_steps", 0),
        "surprises": stats.get("surprises", 0),
    }


def run_exam(tasks: List[Any], repeat: int, countdown: int = 8, skills: bool = False, plans: bool = True, seeds: Optional[Dict[str, int]] = None) -> int:
    from browser_dom import BrowserDOMClient
    from config import AppConfig
    from safety_gate import RunControl
    from win_bridge import WindowsBridge

    cfg = AppConfig.from_env()
    if not cfg.api_key:
        print("GEMINI_API_KEY is not set in .env.")
        return 2
    problems = preflight(tasks, cfg.extension_port)
    if problems:
        print("The exam did not start:\n- " + "\n- ".join(problems))
        return 2

    print(f"{len(tasks) * repeat} runs. The agent will use your mouse, keyboard and browser. Esc twice or Ctrl+Alt+Esc stops everything.")
    for i in range(countdown, 0, -1):
        print(f"\rStarting in {i}s (Ctrl+C to cancel) ", end="", flush=True)
        time.sleep(1)
    print()

    out = ROOT / "logs" / "exam" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    server = ExamServer()
    dom = BrowserDOMClient(port=cfg.cdp_port, extension_port=cfg.extension_port, enabled=cfg.enable_browser_dom)
    bridge = WindowsBridge(
        monitor_index=cfg.monitor_index, max_frame_width=cfg.max_frame_width, jpeg_quality=cfg.jpeg_quality,
        max_elements=cfg.max_elements, browser_dom=dom, mouse_speed="fast", exclude_apps=cfg.exclude_apps,
    )
    rep: Dict[str, Any] = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "code_version": code_version(), "complete": False,
        "models": {"decision": cfg.decision2_model, "planner": cfg.planner_model}, "skills": skills, "plans": plans, "seeds": seeds or {},
        "results": [],
    }

    def save() -> None:
        rep["summary"] = summarize(rep["results"])
        (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    from game_tasks import GameTask

    try:
        if any(not isinstance(t, GameTask) for t in tasks):
            open_page(server, "/start")
        with RunControl(bridge) as ctl:
            for rnd in range(repeat):
                for task in tasks:
                    if isinstance(task, GameTask):
                        row = _run_game(task, rnd, out, bridge, cfg, ctl)
                        if ctl.should_stop() or row["reason"].startswith("Stopped: you"):
                            print("Stopped by you. This task is not counted.")
                            return 1
                        rep["results"].append(row)
                        save()
                        print(f"{'PASS' if row['passed'] else 'FAIL'} {task.id:16s} {row['steps']:4d} ticks {row['seconds']:5.0f}s  "
                              f"{row['end_reason']:10s} {row['check'][:90]}", flush=True)
                        continue
                    row = run_task_once(
                        task, out / f"{task.id}_{rnd + 1}", (seeds or {}).get(task.id, 0) + rnd, server, bridge, cfg, ctl.should_stop, ctl.should_pause,
                        # --skills: what was learned in this exam (round 1) may be used later in it (round 2). Never the PC's own memory.
                        learned=out if skills else None, trajectories=out / "trajectories", plans=plans)
                    if row is None:
                        print("Stopped by you. This task is not counted.")
                        return 1
                    row["round"] = rnd + 1
                    rep["results"].append(row)
                    save()
                    print(f"{'PASS' if row['passed'] else 'FAIL'} {task.id:16s} {row['steps']:2d} steps {row['seconds']:5.0f}s  {row['end_reason']:18s} "
                          f"{row['check'][:90]}", flush=True)
            rep["complete"] = True
    finally:
        save()
        close_exam_tab()
        bridge.close()
        server.close()
        print_summary(rep)
        print(f"Report: {out / 'report.json'}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-task exam for the desktop agent")
    ap.add_argument("--list", action="store_true", help="Show the tasks")
    ap.add_argument("--run", action="store_true", help="Run the exam on this PC")
    ap.add_argument("--tasks", default="", help="Comma-separated task ids or categories (files, apps, web, trust)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--skills", action="store_true", help="Let later rounds reuse methods saved from verified runs in this exam")
    ap.add_argument("--no-plans", action="store_true", help="Use the old step-by-step loop, to compare")
    ap.add_argument("--unseen", action="store_true", help="Kinds of tasks the agent never trains on, with values no exam has used before")
    ap.add_argument("--seed", type=int, default=None, help="With --unseen: the same values again, e.g. to compare two versions fairly")
    ap.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
    args = ap.parse_args(argv)
    if args.compare:
        compare(*(json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare))
        return 0
    from game_tasks import GAME_TASKS
    from task_factory import HELD_OUT, fresh_seeds

    want = {x.strip() for x in args.tasks.split(",") if x.strip()}
    every = list(HELD_OUT) if args.unseen else list(TASKS) + list(GAME_TASKS) + list(HELD_OUT)
    unknown = want - {t.id for t in every} - {t.category for t in every}
    if unknown:
        ap.error(f"unknown tasks: {', '.join(sorted(unknown))}")
    # Game tasks take minutes each and open their own browser, so they run only when named (e.g. --tasks game).
    tasks = [t for t in every if (t.id in want or t.category in want) if want] or list(HELD_OUT if args.unseen else TASKS)
    if args.run:
        seeds = None
        if args.unseen:
            seeds = {t.id: args.seed for t in tasks} if args.seed is not None else fresh_seeds(tasks, ROOT / "logs" / "exam" / "used_seeds.json")
        return run_exam(tasks, max(1, args.repeat), skills=args.skills, plans=not args.no_plans, seeds=seeds)
    for t in tasks:
        print(f"{t.category:6s} {t.id}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
