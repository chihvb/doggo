"""Live log monitor for the Win computer-use agent.

Tails the newest trajectory JSONL in logs/trajectories/ and flags:
  - failed executions / execution errors / empty hotkeys
  - repeated identical launch_app / focus_window calls (window-switch loops)
  - long streaks of steps with no screen change (stuck)
  - agent process down / restarted

Alerts are appended to logs/monitor/alerts.log (WARN/ERROR only) and the reader
offset is persisted in logs/monitor/state.json so restarts resume cleanly.

Usage: python log_monitor.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
TRAJ_DIR = ROOT / "logs" / "trajectories"
MON_DIR = ROOT / "logs" / "monitor"
ALERTS_LOG = MON_DIR / "alerts.log"
STATE_FILE = MON_DIR / "state.json"
PID_FILE = MON_DIR / "monitor.pid"
INTERVAL_SEC = 1.5
NO_CHANGE_STREAK_LIMIT = 5


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def _alert(severity: str, kind: str, message: str, step: Optional[int] = None, source: str = "") -> None:
    MON_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "severity": severity,
        "kind": kind,
        "step": step,
        "source": source,
        "message": message,
    }
    with ALERTS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _log(f"{severity} [{kind}] {message}")


def _load_state() -> Dict[str, Any]:
    try:
        if STATE_FILE.exists():
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"files": {}, "agent_pid": None}


def _save_state(state: Dict[str, Any]) -> None:
    MON_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass


def _newest_trajectory() -> Optional[Path]:
    files = glob.glob(str(TRAJ_DIR / "run_*.jsonl"))
    if not files:
        return None
    return Path(max(files, key=lambda p: os.path.getmtime(p)))


def _agent_pid() -> Optional[int]:
    try:
        import psutil  # type: ignore

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info.get("name") or "").lower()
                cmd = proc.info.get("cmdline") or []
                if name.startswith("python") and any("main.py" == str(c).lower() or str(c).lower().endswith("\\main.py") for c in cmd):
                    return int(proc.info["pid"])
            except Exception:
                continue
    except Exception:
        pass
    return None


def _fmt_rec(d: Dict[str, Any]) -> Dict[str, Any]:
    dec = d.get("decision") or {}
    obs = d.get("observation") or {}
    action = str(dec.get("action") or "")
    target = (
        dec.get("target_label")
        or dec.get("app_or_url")
        or dec.get("window_title_query")
        or "+".join(dec.get("hotkey") or [])
        or (dec.get("text") or "")[:30]
        or ""
    )
    return {
        "step": d.get("step_index"),
        "action": action,
        "target": str(target).strip().lower(),
        "raw_target": str(target),
        "note": str(d.get("execution_note") or ""),
        "executed": bool(d.get("executed")),
        "changed": bool(d.get("state_changed")),
        "window": str(d.get("window_title") or ""),
        "app_or_url": str(dec.get("app_or_url") or ""),
        "window_query": str(dec.get("window_title_query") or ""),
        "hotkey": dec.get("hotkey"),
        "goal": str(d.get("goal") or "")[:80],
    }


class Monitor:
    def __init__(self) -> None:
        self.state = _load_state()
        self.recent: List[Dict[str, Any]] = []
        self.no_change_streak = 0
        self.last_pid_check = 0.0

    def _analyze(self, rec: Dict[str, Any], source: str) -> None:
        step = rec["step"]
        action = rec["action"]
        note = rec["note"]
        self.recent.append(rec)
        self.recent = self.recent[-12:]
        if rec["changed"]:
            self.no_change_streak = 0
        else:
            self.no_change_streak += 1

        # 1. Hard execution failures
        if not rec["executed"] and action != "done":
            kind = "EXECUTION_FAILED"
            if "hotkey" in action and ("empty hotkey" in note.lower() or not rec.get("hotkey")):
                kind = "EMPTY_HOTKEY"
            elif action == "focus_window":
                kind = "FOCUS_FAILED"
            _alert("ERROR", kind, f"step {step}: {action}({rec['raw_target']!r}) -> {note}", step, source)
        elif note.startswith("Execution error"):
            _alert("ERROR", "EXECUTION_ERROR", f"step {step}: {note}", step, source)
        elif action == "focus_window" and "Windows refused" in note:
            _alert("ERROR", "FOCUS_REFUSED", f"step {step}: {note}", step, source)

        # 2. Switch/launch loops: 3 identical launch/focus calls within the last 5 steps
        if action in {"launch_app", "focus_window"}:
            key = (action, rec["target"])
            same = [r for r in self.recent[-5:] if (r["action"], r["target"]) == key]
            if len(same) >= 3:
                _alert(
                    "WARN",
                    "SWITCH_LOOP",
                    f"step {step}: {action}({rec['raw_target']!r}) repeated {len(same)}x in last 5 steps "
                    f"(last note: {note})",
                    step,
                    source,
                )

        # 3. Repeated identical action with no state change (click/type/hotkey loops)
        if action not in {"done", "wait", "scroll"}:
            key = (action, rec["target"])
            tail = self.recent[-6:]
            same_nochange = [r for r in tail if (r["action"], r["target"]) == key and not r["changed"]]
            if len(same_nochange) >= 3:
                # Only alert once per step and only if the pattern is dense
                _alert(
                    "WARN",
                    "REPEAT_NO_EFFECT",
                    f"step {step}: {action}({rec['raw_target']!r}) had no effect {len(same_nochange)}x "
                    f"in last 6 steps (note: {note})",
                    step,
                    source,
                )

        # 4. Long no-change streak
        if self.no_change_streak == NO_CHANGE_STREAK_LIMIT:
            acts = Counter(r["action"] for r in self.recent[-NO_CHANGE_STREAK_LIMIT:])
            _alert(
                "WARN",
                "STUCK_NO_CHANGE",
                f"step {step}: {self.no_change_streak} consecutive steps with no screen change "
                f"(window='{rec['window'][:40]}', actions={dict(acts)})",
                step,
                source,
            )

        # 5. Informational: URL opened in existing browser / window reused (confirms fixes are working)
        if action == "launch_app" and ("Reused existing" in note or "Reused existing browser" in note):
            _log(f"OK step {step}: {note}")

    def poll(self) -> None:
        newest = _newest_trajectory()
        if newest is not None:
            key = newest.name
            offsets: Dict[str, int] = self.state.setdefault("files", {})
            size = newest.stat().st_size
            if key not in offsets:
                # First time seeing this file: skip what already existed before the monitor started
                offsets[key] = size
                _save_state(self.state)
                _log(f"watching {key} from offset {size}")
            off = int(offsets.get(key, 0))
            if size < off:  # truncated/rotated
                off = 0
            if size > off:
                try:
                    with newest.open("rb") as fh:
                        fh.seek(off)
                        raw = fh.read()
                    # Only consume complete lines (newline-terminated)
                    last_nl = raw.rfind(b"\n")
                    if last_nl >= 0:
                        complete_bytes = raw[: last_nl + 1]
                        offsets[key] = off + len(complete_bytes)
                        complete = complete_bytes.decode("utf-8", errors="replace")
                        for line in complete.splitlines():
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                d = json.loads(line)
                            except Exception:
                                continue
                            self._analyze(_fmt_rec(d), key)
                        # Cap stored offsets to recent files
                        if len(offsets) > 12:
                            for old_key in sorted(offsets, key=lambda k: offsets[k])[:-12]:
                                if old_key != key:
                                    offsets.pop(old_key, None)
                        _save_state(self.state)
                except Exception as exc:
                    _log(f"read error on {key}: {exc}")

        now = time.time()
        if now - self.last_pid_check >= 8.0:
            self.last_pid_check = now
            pid = _agent_pid()
            prev = self.state.get("agent_pid")
            if pid is None:
                _alert("ERROR", "AGENT_DOWN", "No running main.py agent process detected.")
            elif prev and prev != pid:
                _log(f"agent process changed: PID {prev} -> {pid}")
            self.state["agent_pid"] = pid
            _save_state(self.state)


def main() -> None:
    MON_DIR.mkdir(parents=True, exist_ok=True)
    # Single-instance guard
    try:
        if PID_FILE.exists():
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip() or "0")
            if old_pid and old_pid != os.getpid():
                import psutil  # type: ignore

                if psutil.pid_exists(old_pid):
                    proc = psutil.Process(old_pid)
                    if "log_monitor.py" in " ".join(proc.cmdline() or []):
                        _log(f"monitor already running (PID {old_pid}); exiting.")
                        return
    except Exception:
        pass
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    _log(f"log monitor started (PID {os.getpid()})")
    mon = Monitor()
    try:
        while True:
            mon.poll()
            time.sleep(INTERVAL_SEC)
    except KeyboardInterrupt:
        _log("log monitor stopped.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
