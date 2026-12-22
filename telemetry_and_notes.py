"""Freefall-inspired 6-Clock Latency Telemetry, Per-App Notes (memory/app_notes.json), and --doctor Self-Check."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SixClockTelemetry:
    """Logs 6 exact per-action latency clocks to local JSONL (observation, decision, inference, dispatch, app_response, total)."""

    def __init__(self, log_dir: str = "logs/telemetry") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"clocks_{ts}.jsonl"
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        action: str,
        target: str,
        status: str,
        observation_ms: float = 0.0,
        decision_ms: float = 0.0,
        inference_ms: float = 0.0,
        dispatch_ms: float = 0.0,
        app_response_ms: float = 0.0,
    ) -> Dict[str, Any]:
        total_ms = round(observation_ms + decision_ms + inference_ms + dispatch_ms + app_response_ms, 1)
        entry = {
            "ts": round(time.time(), 3),
            "action": action,
            "target": (target or "")[:60],
            "status": status,
            "observation_ms": round(observation_ms, 1),
            "decision_ms": round(decision_ms, 1),
            "inference_ms": round(inference_ms, 1),
            "dispatch_ms": round(dispatch_ms, 1),
            "app_response_ms": round(app_response_ms, 1),
            "total_ms": total_ms,
        }
        self._records.append(entry)
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return entry

    def format_summary_table(self, limit: int = 12) -> str:
        if not self._records:
            return "No actions recorded yet."
        lines = ["Action | Status | Obs | Dec | Inf | Exec | App | Total (ms)"]
        for r in self._records[-limit:]:
            lines.append(
                f"{r['action'][:12]:12s} | {r['status'][:10]:10s} | "
                f"{r['observation_ms']:4.0f} | {r['decision_ms']:3.0f} | {r['inference_ms']:4.0f} | "
                f"{r['dispatch_ms']:4.0f} | {r['app_response_ms']:4.0f} | {r['total_ms']:5.0f}"
            )
        return "\n".join(lines)


class AppNotesStore:
    """User-pinned per-app notes (up to 10 apps, 5 notes each), injected ONLY when that app is active."""

    def __init__(self, path: str = "memory/app_notes.json", max_apps: int = 10, max_notes_per_app: int = 5) -> None:
        self.path = Path(path)
        self.max_apps = max_apps
        self.max_notes_per_app = max_notes_per_app
        self._data: Dict[str, List[str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._data = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {str(k).lower().strip(): [str(n) for n in v if str(n).strip()] for k, v in raw.items() if isinstance(v, list)}
        except Exception:
            self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def add_note(self, app_name: str, note: str) -> str:
        key = (app_name or "").strip().lower()
        txt = (note or "").strip()
        if not key or not txt:
            return "Usage: /note add <app> | <instruction>"
        if key not in self._data and len(self._data) >= self.max_apps:
            return f"Limit reached ({self.max_apps} apps). Remove an app first with /note clear <app>."
        bucket = self._data.setdefault(key, [])
        if txt not in bucket:
            bucket.append(txt)
        self._data[key] = bucket[-self.max_notes_per_app :]
        self._save()
        return f"Saved note for '{key}' ({len(self._data[key])}/{self.max_notes_per_app})."

    def clear_app(self, app_name: str) -> str:
        key = (app_name or "").strip().lower()
        if key in self._data:
            del self._data[key]
            self._save()
            return f"Cleared notes for '{key}'."
        return f"No notes saved for '{key}'."

    def list_all(self) -> Dict[str, List[str]]:
        return {k: list(v) for k, v in self._data.items()}

    def format_for_window(self, window_title: str) -> str:
        win_low = (window_title or "").lower()
        if not win_low or not self._data:
            return ""
        hits: List[str] = []
        for app_key, notes in self._data.items():
            if app_key in win_low:
                for n in notes:
                    hits.append(f"[{app_key}] {n}")
        if not hits:
            return ""
        return "User Per-App Notes (apply ONLY in this app; never bypass safety confirmations):\n- " + "\n- ".join(hits)


def run_doctor(config: Any) -> int:
    """Freefall-style setup & readiness diagnostic (`python main.py --doctor`)."""
    print("\n=== Doggo: check of the setup ===\n")
    ok_all = True

    def _check(label: str, passed: bool, detail: str) -> None:
        nonlocal ok_all
        mark = "OK  " if passed else "FAIL"
        if not passed:
            ok_all = False
        print(f"  [{mark}] {label:26s} {detail}")

    # 1. Python version
    py_ok = sys.version_info >= (3, 11)
    _check("Python >= 3.11", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

    # 2. API Key
    key_ok = bool(config.api_key and len(config.api_key) >= 15)
    _check("Gemini key", key_ok, f"{len(config.api_keys) or 1} found" if key_ok else "missing: add one in Settings")

    # 3. Core libraries
    for mod in ("google.genai", "mss", "PIL", "numpy", "pyautogui", "sounddevice", "keyboard", "pydantic"):
        try:
            __import__(mod)
            _check(f"Package: {mod}", True, "installed")
        except Exception as exc:
            _check(f"Package: {mod}", False, f"missing ({exc})")

    # 4. Screen capture
    try:
        import mss  # type: ignore

        with mss.mss() as sct:
            mon = sct.monitors[config.monitor_index if config.monitor_index < len(sct.monitors) else 1]
            _check("Screen Capture (mss)", True, f"Monitor {config.monitor_index}: {mon['width']}x{mon['height']}")
    except Exception as exc:
        _check("Screen Capture (mss)", False, str(exc))

    # 5. Audio input devices
    try:
        import sounddevice as sd  # type: ignore

        dev = sd.query_devices(kind="input")
        _check("Microphone (sounddevice)", True, str(dev.get("name", "default input"))[:48])
    except Exception as exc:
        _check("Microphone (sounddevice)", False, f"No input device ({exc})")

    # 6. Chrome Extension folder & CDP check
    ext_manifest = Path(__file__).parent / "chrome_extension" / "manifest.json"
    _check(
        "Chrome Extension files",
        ext_manifest.exists(),
        str(ext_manifest.parent) if ext_manifest.exists() else "chrome_extension/ missing",
    )

    # 7. Live Gemini API ping (gemini-3.1-flash-lite)
    if key_ok:
        try:
            from google import genai

            t0 = time.monotonic()
            client = genai.Client(api_key=config.api_key, http_options={"api_version": "v1beta"})
            resp = client.models.generate_content(model="gemini-3.1-flash-lite", contents="Reply with just OK")
            dt = (time.monotonic() - t0) * 1000.0
            txt = (resp.text or "").strip()[:20]
            _check("Gemini API Ping", bool(txt), f"gemini-3.1-flash-lite -> '{txt}' ({dt:.0f}ms)")
        except Exception as exc:
            _check("Gemini API Ping", False, str(exc)[:90])

    print("\n" + ("Everything works." if ok_all else "The lines marked FAIL need attention.") + "\n")
    return 0 if ok_all else 1


def summarize_latest_telemetry_log(telemetry_dir: str = "logs/telemetry") -> str:
    """Compute a crisp Level-2 scorecard from the most recent clocks_*.jsonl session file."""
    base = Path(telemetry_dir)
    if not base.exists():
        return "No telemetry logs found yet (run the agent first)."
    files = sorted(base.glob("clocks_*.jsonl"))
    if not files:
        return "No telemetry logs found yet (run the agent first)."
    latest = files[-1]
    rows = []
    for line in latest.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return f"Latest log {latest.name} has 0 recorded actions."
    n = len(rows)
    ok = sum(1 for r in rows if r.get("status") == "EXECUTED")
    ne = sum(1 for r in rows if r.get("status") == "NO_EFFECT")
    fail = sum(1 for r in rows if r.get("status") == "FAILED")
    avg_tot = sum(float(r.get("total_ms", 0.0)) for r in rows) / n
    avg_obs = sum(float(r.get("observation_ms", 0.0)) for r in rows) / n
    avg_exec = sum(float(r.get("dispatch_ms", 0.0)) for r in rows) / n
    avg_app = sum(float(r.get("app_response_ms", 0.0)) for r in rows) / n
    return (
        f"=== Live Telemetry Scorecard ({latest.name}) ===\n"
        f"  Steps: {n} | EXECUTED: {ok} ({ok*100.0/n:.1f}%) | NO_EFFECT: {ne} ({ne*100.0/n:.1f}%) | FAILED: {fail}\n"
        f"  Avg Clocks: Obs={avg_obs:.0f}ms | Exec={avg_exec:.0f}ms | Settle={avg_app:.0f}ms | Total={avg_tot:.0f}ms"
    )
