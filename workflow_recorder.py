"""Programming-by-Demonstration (PbD) workflow recorder and persistent generalized workflow library.

Records real user mouse clicks/drags, typed text, hotkeys, active window titles, Windows UIA
element labels directly under the cursor, and compressed screen keyframes — then hands the
trace to System 2 (`gemini-flash-latest` / `gemini-3.1-flash-lite`) to generalize into a
reusable, parameterized, UIA-aware automation workflow saved in `memory/workflows.json`.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

VK_LBUTTON = 0x01
VK_RBUTTON = 0x02

IGNORED_HOTKEY_NAMES = {"f8", "f9", "f10"}
MODIFIER_KEYS = {
    "ctrl", "left ctrl", "right ctrl", "control",
    "shift", "left shift", "right shift",
    "alt", "left alt", "right alt", "alt gr",
    "windows", "left windows", "right windows", "win",
}
SPECIAL_KEYS = {
    "enter", "tab", "esc", "escape", "backspace", "delete",
    "up", "down", "left", "right", "home", "end", "page up", "page down",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f11", "f12",
}


class WorkflowParameter(BaseModel):
    name: str = Field(..., description="Short snake_case parameter name, e.g. 'search_query' or 'file_name'")
    description: str = Field(..., description="What this parameter controls")
    example_value: str = Field(default="", description="The value the user demonstrated during recording")


class GeneralizedStep(BaseModel):
    step_number: int = Field(..., ge=1)
    intent: str = Field(..., description="Clear human-readable goal of this step")
    action_hint: str = Field(
        ...,
        description="High-level action type: launch_app | focus_window | click_ui | type_text | press_hotkey | drag_mouse | scroll_screen | close_window",
    )
    target_app: str = Field(default="", description="App or window title where this step happens")
    target_control_hint: str = Field(
        default="",
        description="Semantic UIA button/field label or shortcut hint (never brittle raw pixels unless canvas/drawing)",
    )
    value_template: str = Field(
        default="",
        description="Text/URL/hotkey value, using {{param_name}} placeholders for variable inputs",
    )
    verification_check: str = Field(
        default="",
        description="What visual or UI state confirms this step succeeded before moving on",
    )


class GeneralizedWorkflow(BaseModel):
    id: str = Field(..., description="Short snake_case slug, e.g. 'search_google_images'")
    name: str = Field(..., description="Short readable title (3-6 words)")
    summary: str = Field(..., description="1-2 sentence description of the generalized task")
    parameters: List[WorkflowParameter] = Field(default_factory=list)
    steps: List[GeneralizedStep] = Field(default_factory=list)
    apps_used: List[str] = Field(default_factory=list)
    created_at: str = ""
    raw_events_count: int = 0


@dataclass
class RecordedEvent:
    timestamp: float
    kind: str  # click | double_click | right_click | drag | type | hotkey | start | stop
    window_title: str = ""
    control_label: str = ""
    x_norm: Optional[int] = None
    y_norm: Optional[int] = None
    to_x_norm: Optional[int] = None
    to_y_norm: Optional[int] = None
    text: str = ""
    keys: List[str] = field(default_factory=list)
    keyframe_index: Optional[int] = None

    def to_prompt_line(self, t0: float) -> str:
        dt = max(0.0, self.timestamp - t0)
        kf = f" [Keyframe #{self.keyframe_index}]" if self.keyframe_index is not None else ""
        win = f"win='{self.window_title}'" if self.window_title else "win='Desktop'"
        ctrl = f" control='{self.control_label}'" if self.control_label else ""
        if self.kind in {"click", "double_click", "right_click"}:
            return f"t+{dt:4.1f}s | {self.kind.upper():12s} | {win}{ctrl} | xy=({self.x_norm},{self.y_norm}){kf}"
        if self.kind == "drag":
            return (
                f"t+{dt:4.1f}s | {'DRAG':12s} | {win}{ctrl} | "
                f"from=({self.x_norm},{self.y_norm}) -> to=({self.to_x_norm},{self.to_y_norm}){kf}"
            )
        if self.kind == "type":
            return f"t+{dt:4.1f}s | {'TYPE_TEXT':12s} | {win}{ctrl} | text={self.text!r}{kf}"
        if self.kind == "hotkey":
            return f"t+{dt:4.1f}s | {'HOTKEY':12s} | {win} | keys={'+'.join(self.keys)}{kf}"
        return f"t+{dt:4.1f}s | {self.kind.upper():12s} | {win}{kf}"


@dataclass
class RecordedSession:
    started_at: float
    ended_at: float
    events: List[RecordedEvent] = field(default_factory=list)
    keyframes: List[Tuple[int, bytes]] = field(default_factory=list)  # (keyframe_index, jpeg_bytes)
    user_narration: str = ""

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.ended_at - self.started_at)

    @property
    def meaningful_event_count(self) -> int:
        return sum(1 for e in self.events if e.kind not in {"start", "stop"})


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return cleaned[:48] or f"workflow_{int(time.time())}"


class WorkflowLibrary:
    """Persistent JSON library of generalized workflows stored in memory/workflows.json."""

    def __init__(self, path: str = "memory/workflows.json") -> None:
        self.path = Path(path)
        self._workflows: List[GeneralizedWorkflow] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._workflows = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._workflows = [GeneralizedWorkflow.model_validate(item) for item in raw]
        except Exception as exc:
            logger.warning("Failed to load workflows from %s (%s); starting fresh.", self.path, exc)
            self._workflows = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [wf.model_dump() for wf in self._workflows]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def save_workflow(self, workflow: GeneralizedWorkflow) -> GeneralizedWorkflow:
        if not workflow.id:
            workflow.id = _slugify(workflow.name)
        else:
            workflow.id = _slugify(workflow.id)
        if not workflow.created_at:
            workflow.created_at = time.strftime("%Y-%m-%d %H:%M:%S")

        self._workflows = [wf for wf in self._workflows if wf.id != workflow.id]
        self._workflows.append(workflow)
        self._save()
        return workflow

    def list_workflows(self) -> List[GeneralizedWorkflow]:
        return list(self._workflows)

    def get_latest(self) -> Optional[GeneralizedWorkflow]:
        return self._workflows[-1] if self._workflows else None

    def find(self, query: str) -> Optional[GeneralizedWorkflow]:
        q = (query or "").strip().lower()
        if not q or q in {"latest", "last", "recent", "that", "it"}:
            return self.get_latest()
        for wf in reversed(self._workflows):
            if wf.id.lower() == q or wf.name.lower() == q:
                return wf
        for wf in reversed(self._workflows):
            if q in wf.id.lower() or q in wf.name.lower() or q in wf.summary.lower():
                return wf
        q_tokens = set(re.findall(r"[a-z0-9]+", q))
        best_wf: Optional[GeneralizedWorkflow] = None
        best_overlap = 0
        for wf in reversed(self._workflows):
            hay = set(re.findall(r"[a-z0-9]+", f"{wf.id} {wf.name} {wf.summary}".lower()))
            overlap = len(q_tokens & hay)
            if overlap > best_overlap:
                best_overlap = overlap
                best_wf = wf
        return best_wf if best_overlap > 0 else None

    @staticmethod
    def build_execution_prompt(
        workflow: GeneralizedWorkflow,
        overrides: Optional[Dict[str, Any]] = None,
        extra_instruction: str = "",
    ) -> str:
        """Render a generalized workflow into a clear, parameterized execution plan for Gemini 4 Live."""
        resolved_params: Dict[str, str] = {}
        for p in workflow.parameters:
            resolved_params[p.name] = p.example_value
        if overrides:
            for k, v in overrides.items():
                if v is not None and str(v).strip() != "":
                    resolved_params[str(k).strip()] = str(v)

        def _subst(text: str) -> str:
            out = text
            for k, v in resolved_params.items():
                out = out.replace(f"{{{{{k}}}}}", v)
            return out

        lines = [
            f"AUTOMATE GENERALIZED WORKFLOW: '{workflow.name}' (id={workflow.id})",
            f"Summary: {workflow.summary}",
        ]
        if resolved_params:
            param_str = ", ".join(f"{k}={v!r}" for k, v in resolved_params.items())
            lines.append(f"Parameters: {param_str}")
        if extra_instruction.strip():
            lines.append(f"User override note: {extra_instruction.strip()}")
        lines.append("")
        lines.append("Follow these generalized steps sequentially, adapting to the live screen and real UIA controls:")
        for step in workflow.steps:
            val = _subst(step.value_template)
            val_part = f" | value={val!r}" if val else ""
            ctrl_part = f" | control={step.target_control_hint!r}" if step.target_control_hint else ""
            app_part = f" [{step.target_app}]" if step.target_app else ""
            chk_part = f" | verify: {_subst(step.verification_check)}" if step.verification_check else ""
            lines.append(
                f"{step.step_number}. ({step.action_hint}){app_part} {_subst(step.intent)}{ctrl_part}{val_part}{chk_part}"
            )
        lines.append("")
        lines.append(
            "Execute step-by-step using your Windows tools (launch_app, focus_window, click_ui, type_text, press_hotkey, etc.). "
            "If an app is already open, focus it instead of relaunching. Call mark_done once all steps are visually verified."
        )
        return "\n".join(lines)


class WorkflowRecorder:
    """Lightweight Windows user-action + screen-keyframe recorder with zero extra pip dependencies."""

    def __init__(
        self,
        bridge: Any,
        max_keyframes: int = 12,
        on_event_count: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.bridge = bridge
        self.max_keyframes = max_keyframes
        self._on_event_count = on_event_count

        self._recording = False
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._mouse_thread: Optional[threading.Thread] = None
        self._kb_hook: Any = None

        self._started_at: float = 0.0
        self._events: List[RecordedEvent] = []
        self._keyframes: List[Tuple[int, bytes]] = []
        self._text_buf: List[str] = []
        self._text_last_ts: float = 0.0
        self._text_window: str = ""
        self._text_control: str = ""
        self._narration_chunks: List[str] = []

    @property
    def is_recording(self) -> bool:
        return self._recording

    def append_narration(self, text: str) -> None:
        """Optionally capture user voice narration spoken during a demonstration."""
        cleaned = (text or "").strip()
        if self._recording and cleaned:
            with self._lock:
                self._narration_chunks.append(cleaned)

    def start(self) -> bool:
        with self._lock:
            if self._recording:
                return False
            self._recording = True
            self._stop_flag.clear()
            self._started_at = time.time()
            self._events = []
            self._keyframes = []
            self._text_buf = []
            self._text_last_ts = 0.0
            self._text_window = ""
            self._text_control = ""
            self._narration_chunks = []

        # Capture initial keyframe
        kf_idx = self._capture_keyframe(marker_norm=None)
        win_title = self._get_foreground_title()
        self._append_event(
            RecordedEvent(
                timestamp=time.time(),
                kind="start",
                window_title=win_title,
                keyframe_index=kf_idx,
            )
        )

        # Start mouse polling thread (Win32 GetAsyncKeyState)
        self._mouse_thread = threading.Thread(
            target=self._mouse_poll_loop,
            name="workflow_mouse_recorder",
            daemon=True,
        )
        self._mouse_thread.start()

        # Start keyboard hook (uses already-installed `keyboard` package)
        try:
            import keyboard  # type: ignore

            self._kb_hook = keyboard.hook(self._on_key_event)
        except Exception as exc:
            logger.warning("Keyboard hook unavailable for recording (%s); mouse actions will still record.", exc)
            self._kb_hook = None

        logger.info("Workflow recording started.")
        return True

    def stop(self) -> Optional[RecordedSession]:
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            self._stop_flag.set()

        if self._kb_hook is not None:
            try:
                import keyboard  # type: ignore

                keyboard.unhook(self._kb_hook)
            except Exception:
                pass
            self._kb_hook = None

        if self._mouse_thread is not None and self._mouse_thread.is_alive():
            self._mouse_thread.join(timeout=0.5)
        self._mouse_thread = None

        self._flush_text_buffer()
        kf_idx = self._capture_keyframe(marker_norm=None, force=True)
        win_title = self._get_foreground_title()
        self._append_event(
            RecordedEvent(
                timestamp=time.time(),
                kind="stop",
                window_title=win_title,
                keyframe_index=kf_idx,
            )
        )

        with self._lock:
            session = RecordedSession(
                started_at=self._started_at,
                ended_at=time.time(),
                events=list(self._events),
                keyframes=list(self._keyframes),
                user_narration=" ".join(self._narration_chunks).strip(),
            )
        logger.info(
            "Workflow recording stopped: %d meaningful events, %d keyframes (%.1fs).",
            session.meaningful_event_count,
            len(session.keyframes),
            session.duration_sec,
        )
        return session

    def _append_event(self, event: RecordedEvent) -> None:
        with self._lock:
            self._events.append(event)
            meaningful = sum(1 for e in self._events if e.kind not in {"start", "stop"})
        if self._on_event_count is not None and event.kind not in {"start", "stop"}:
            try:
                self._on_event_count(meaningful)
            except Exception:
                pass

    def _capture_keyframe(
        self,
        marker_norm: Optional[Tuple[int, int]],
        force: bool = False,
    ) -> Optional[int]:
        with self._lock:
            if not force and len(self._keyframes) >= self.max_keyframes - 1:
                return None
            if force and len(self._keyframes) >= self.max_keyframes:
                # Replace penultimate keyframe slot only if needed; otherwise append up to max_keyframes + 1
                pass
        try:
            jpeg_bytes, _, _ = self.bridge.capture_keyframe_jpeg(
                max_width=960,
                quality=68,
                marker_norm=marker_norm,
            )
            if not jpeg_bytes:
                return None
            with self._lock:
                idx = len(self._keyframes) + 1
                self._keyframes.append((idx, jpeg_bytes))
                return idx
        except Exception as exc:
            logger.debug("Keyframe capture skipped: %s", exc)
            return None

    @staticmethod
    def _get_foreground_title() -> str:
        if sys.platform != "win32":
            return "Desktop"
        try:
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            if not hwnd:
                return "Desktop"
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            return buf.value.strip() or "Desktop"
        except Exception:
            return "Desktop"

    @staticmethod
    def _is_point_on_overlay(x_px: int, y_px: int) -> bool:
        """Ignore clicks on our own floating avatar overlay so REC/STOP clicks never pollute the trace."""
        if sys.platform != "win32":
            return False
        try:
            import ctypes.wintypes as wintypes

            user32 = ctypes.windll.user32
            pt = wintypes.POINT(int(x_px), int(y_px))
            hwnd = user32.WindowFromPoint(pt)
            if not hwnd:
                return False
            # Walk up to top-level ancestor window (GA_ROOT = 2)
            root_hwnd = user32.GetAncestor(hwnd, 2) or hwnd
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(root_hwnd, buf, 256)
            return buf.value.strip() in {
                "GeminiLiveAvatarOverlay",
                "GeminiLiveTextChat",
                "WinLiveDogAvatarOverlay",
                "WinLiveTextChat",
                "WinLiveTennisBall",
            }
        except Exception:
            return False

    def _px_to_norm(self, x_px: int, y_px: int) -> Tuple[int, int]:
        try:
            mon = self.bridge.get_monitor_rect()
            rx = int(round((x_px - mon["left"]) / max(1, mon["width"]) * 1000.0))
            ry = int(round((y_px - mon["top"]) / max(1, mon["height"]) * 1000.0))
            return max(0, min(1000, rx)), max(0, min(1000, ry))
        except Exception:
            return 500, 500

    def _mouse_poll_loop(self) -> None:
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        import ctypes.wintypes as wintypes

        l_down = False
        r_down = False
        l_down_pos: Tuple[int, int] = (0, 0)
        l_down_label: str = ""
        l_down_win: str = ""
        last_click_time: float = 0.0
        last_click_pos: Tuple[int, int] = (-999, -999)

        while not self._stop_flag.is_set():
            try:
                now = time.time()
                # Flush buffered typing after 1.5s of inactivity
                if self._text_buf and (now - self._text_last_ts) >= 1.5:
                    self._flush_text_buffer()

                l_now = bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)
                r_now = bool(user32.GetAsyncKeyState(VK_RBUTTON) & 0x8000)
                pt = wintypes.POINT()
                user32.GetCursorPos(ctypes.byref(pt))
                px, py = int(pt.x), int(pt.y)

                # Left button pressed down
                if l_now and not l_down:
                    l_down = True
                    if not self._is_point_on_overlay(px, py):
                        l_down_pos = (px, py)
                        l_down_win, l_down_label = self.bridge.inspect_point_label(px, py)
                    else:
                        l_down_pos = (-1, -1)

                # Left button released
                elif not l_now and l_down:
                    l_down = False
                    if l_down_pos[0] >= 0 and not self._is_point_on_overlay(px, py):
                        self._flush_text_buffer()
                        dist = math.hypot(px - l_down_pos[0], py - l_down_pos[1])
                        x1n, y1n = self._px_to_norm(l_down_pos[0], l_down_pos[1])
                        x2n, y2n = self._px_to_norm(px, py)
                        if dist >= 22.0:
                            kf_idx = self._capture_keyframe(marker_norm=(x2n, y2n))
                            self._append_event(
                                RecordedEvent(
                                    timestamp=now,
                                    kind="drag",
                                    window_title=l_down_win or self._get_foreground_title(),
                                    control_label=l_down_label,
                                    x_norm=x1n,
                                    y_norm=y1n,
                                    to_x_norm=x2n,
                                    to_y_norm=y2n,
                                    keyframe_index=kf_idx,
                                )
                            )
                        else:
                            is_double = (
                                (now - last_click_time) <= 0.42
                                and math.hypot(px - last_click_pos[0], py - last_click_pos[1]) <= 12.0
                            )
                            last_click_time = now
                            last_click_pos = (px, py)
                            if is_double and self._events and self._events[-1].kind == "click":
                                with self._lock:
                                    self._events[-1].kind = "double_click"
                            else:
                                kf_idx = self._capture_keyframe(marker_norm=(x1n, y1n))
                                self._append_event(
                                    RecordedEvent(
                                        timestamp=now,
                                        kind="click",
                                        window_title=l_down_win or self._get_foreground_title(),
                                        control_label=l_down_label,
                                        x_norm=x1n,
                                        y_norm=y1n,
                                        keyframe_index=kf_idx,
                                    )
                                )

                # Right button click
                if r_now and not r_down:
                    r_down = True
                    if not self._is_point_on_overlay(px, py):
                        self._flush_text_buffer()
                        win_t, ctrl_l = self.bridge.inspect_point_label(px, py)
                        xn, yn = self._px_to_norm(px, py)
                        kf_idx = self._capture_keyframe(marker_norm=(xn, yn))
                        self._append_event(
                            RecordedEvent(
                                timestamp=now,
                                kind="right_click",
                                window_title=win_t or self._get_foreground_title(),
                                control_label=ctrl_l,
                                x_norm=xn,
                                y_norm=yn,
                                keyframe_index=kf_idx,
                            )
                        )
                elif not r_now and r_down:
                    r_down = False
            except Exception as exc:
                logger.debug("Mouse poll error: %s", exc)

            time.sleep(0.02)

    def _on_key_event(self, event: Any) -> None:
        if not self._recording:
            return
        if getattr(event, "event_type", "") != "down":
            return
        name = (getattr(event, "name", "") or "").lower()
        if not name or name in IGNORED_HOTKEY_NAMES or name in MODIFIER_KEYS:
            return

        now = time.time()
        try:
            import keyboard  # type: ignore

            ctrl = keyboard.is_pressed("ctrl")
            alt = keyboard.is_pressed("alt")
            win = keyboard.is_pressed("windows")
        except Exception:
            ctrl = alt = win = False

        # Modifier chord -> hotkey
        if ctrl or alt or win:
            self._flush_text_buffer()
            combo: List[str] = []
            if ctrl:
                combo.append("ctrl")
            if alt:
                combo.append("alt")
            if win:
                combo.append("win")
            combo.append(name)
            if combo == ["ctrl", "alt", "esc"]:
                return
            kf_idx = self._capture_keyframe(marker_norm=None)
            self._append_event(
                RecordedEvent(
                    timestamp=now,
                    kind="hotkey",
                    window_title=self._get_foreground_title(),
                    keys=combo,
                    keyframe_index=kf_idx,
                )
            )
            return

        # Special navigation / submit keys
        if name in SPECIAL_KEYS:
            if name == "backspace" and self._text_buf:
                with self._lock:
                    self._text_buf.pop()
                    self._text_last_ts = now
                return
            self._flush_text_buffer()
            kf_idx = self._capture_keyframe(marker_norm=None) if name in {"enter", "tab", "esc", "escape"} else None
            self._append_event(
                RecordedEvent(
                    timestamp=now,
                    kind="hotkey",
                    window_title=self._get_foreground_title(),
                    keys=[name],
                    keyframe_index=kf_idx,
                )
            )
            return

        # Printable character -> coalesce into typing buffer
        char = " " if name == "space" else (name if len(name) == 1 else "")
        if char:
            with self._lock:
                if not self._text_buf:
                    self._text_window = self._get_foreground_title()
                    self._text_control = ""
                self._text_buf.append(char)
                self._text_last_ts = now

    def _flush_text_buffer(self) -> None:
        with self._lock:
            if not self._text_buf:
                return
            typed = "".join(self._text_buf)
            win = self._text_window or self._get_foreground_title()
            ctrl = self._text_control
            ts = self._text_last_ts or time.time()
            self._text_buf.clear()
        if typed.strip():
            kf_idx = self._capture_keyframe(marker_norm=None)
            self._append_event(
                RecordedEvent(
                    timestamp=ts,
                    kind="type",
                    window_title=win,
                    control_label=ctrl,
                    text=typed,
                    keyframe_index=kf_idx,
                )
            )
