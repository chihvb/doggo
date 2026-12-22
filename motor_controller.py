"""v16 Tier 0: Continuous 60 Hz Motor Daemon for smooth sustained holds & 3D Pointer-Lock relative look."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"


@dataclass
class MotorCommand:
    """High-level motor state packet produced by the Tier-1 Decision 2 reflex loop."""

    hold_keys: Set[str] = field(default_factory=set)
    tap_keys: list[str] = field(default_factory=list)
    look_dx: int = 0
    look_dy: int = 0
    look_duration_ms: int = 160
    left_hold: bool = False
    right_hold: bool = False
    middle_hold: bool = False
    left_click: bool = False
    right_click: bool = False
    middle_click: bool = False
    left_burst: int = 0


class ContinuousMotorDaemon:
    """Maintains continuous Win32 SendInput keyboard/mouse state at 60 Hz with <5ms kill-switch.

    - Diffs held keys so sustained movement ('w', 'shift') never stutters between ticks.
    - Uses true relative MOUSEEVENTF_MOVE (no MOUSEEVENTF_ABSOLUTE) so 3D Pointer-Lock
      games (Web Minecraft, FPS, 3D viewports) rotate smoothly.
    - Stamps all injected records with INPUT_TAG via win_input so HumanInputGuard never
      confuses agent movement with human takeover.
    """

    def __init__(self, sender=None, human_guard=None) -> None:
        self._sender = sender
        self._human_guard = human_guard
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._held_keys: Set[str] = set()
        self._left_down = False
        self._right_down = False
        self._middle_down = False
        self._look_queue: Deque[Tuple[int, int]] = deque()  # per-16ms (dx, dy) micro-steps

    def _get_sender(self):
        if self._sender is not None:
            return self._sender
        if _IS_WINDOWS:
            try:
                from win_input import default_sender
                return default_sender
            except Exception:
                return None
        return None

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self._thread = threading.Thread(target=self._loop, name="motor_daemon_60hz", daemon=True)
        self._thread.start()
        logger.info("ContinuousMotorDaemon started (60 Hz).")

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self.emergency_stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        logger.info("ContinuousMotorDaemon stopped.")

    def emergency_stop(self) -> None:
        """<5ms kill-switch: immediately release every held key & mouse button and clear queued look deltas."""
        sender = self._get_sender()
        with self._lock:
            self._look_queue.clear()
            keys_to_release = list(self._held_keys)
            self._held_keys.clear()
            left_was = self._left_down
            right_was = self._right_down
            middle_was = self._middle_down
            self._left_down = False
            self._right_down = False
            self._middle_down = False

        if sender is not None:
            for k in keys_to_release:
                try:
                    sender.release_key(k)
                except Exception:
                    pass
            if left_was:
                self._send_mouse_btn(sender, "left", down=False)
            if right_was:
                self._send_mouse_btn(sender, "right", down=False)
            if middle_was:
                self._send_mouse_btn(sender, "middle", down=False)
            try:
                sender.release_all()
            except Exception:
                pass

    def apply_command(self, cmd: MotorCommand) -> None:
        """Apply a new continuous motor state smoothly (diff-based holds + interpolated relative look)."""
        sender = self._get_sender()
        if self._human_guard is not None:
            try:
                self._human_guard.suppress_for(0.45)
            except Exception:
                pass

        desired_keys = {str(k).strip().lower() for k in cmd.hold_keys if str(k).strip()}

        with self._lock:
            to_release = list(self._held_keys - desired_keys)
            to_press = list(desired_keys - self._held_keys)
            self._held_keys = set(desired_keys)

            # Queue smooth 60 Hz relative look micro-steps (replaces stale queued look)
            self._look_queue.clear()
            if cmd.look_dx != 0 or cmd.look_dy != 0:
                steps = max(1, min(20, int(round(max(16, cmd.look_duration_ms) / 16.0))))
                rem_x, rem_y = int(cmd.look_dx), int(cmd.look_dy)
                for i in range(steps):
                    left_steps = steps - i
                    sx = int(round(rem_x / left_steps))
                    sy = int(round(rem_y / left_steps))
                    rem_x -= sx
                    rem_y -= sy
                    if sx != 0 or sy != 0:
                        self._look_queue.append((sx, sy))

            left_change = (cmd.left_hold != self._left_down)
            right_change = (cmd.right_hold != self._right_down)
            middle_change = (cmd.middle_hold != self._middle_down)
            self._left_down = bool(cmd.left_hold)
            self._right_down = bool(cmd.right_hold)
            self._middle_down = bool(cmd.middle_hold)

        if sender is None:
            return

        # 1. Diff-update held keys (zero stutter!)
        for k in to_release:
            try:
                sender.release_key(k)
            except Exception:
                pass
        for k in to_press:
            try:
                sender.press_key(k)
            except Exception:
                pass

        # 2. Update sustained mouse holds (mining/placing)
        if left_change:
            self._send_mouse_btn(sender, "left", down=cmd.left_hold)
        if right_change:
            self._send_mouse_btn(sender, "right", down=cmd.right_hold)
        if middle_change:
            self._send_mouse_btn(sender, "middle", down=cmd.middle_hold)

        # 3. Fire one-shot taps (jump, hotbar slot, attack/place click)
        for tk in cmd.tap_keys:
            k = str(tk).strip().lower()
            if not k or k in desired_keys:
                continue
            try:
                sender.press_key(k)
                time.sleep(0.035)
                sender.release_key(k)
            except Exception:
                pass

        if (cmd.left_click or cmd.left_burst > 0) and not cmd.left_hold:
            clicks = max(1, min(4, int(cmd.left_burst))) if cmd.left_burst > 0 else 1
            for ci in range(clicks):
                self._send_mouse_btn(sender, "left", down=True)
                time.sleep(0.032)
                self._send_mouse_btn(sender, "left", down=False)
                if ci + 1 < clicks:
                    time.sleep(0.055)
        if cmd.right_click and not cmd.right_hold:
            self._send_mouse_btn(sender, "right", down=True)
            time.sleep(0.035)
            self._send_mouse_btn(sender, "right", down=False)
        if cmd.middle_click and not cmd.middle_hold:
            self._send_mouse_btn(sender, "middle", down=True)
            time.sleep(0.035)
            self._send_mouse_btn(sender, "middle", down=False)

    def current_held_keys(self) -> list[str]:
        with self._lock:
            return sorted(self._held_keys)

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break
                step = self._look_queue.popleft() if self._look_queue else None
            if step is not None:
                sender = self._get_sender()
                if sender is not None:
                    self._send_relative_move(sender, step[0], step[1])
            time.sleep(0.016)

    @staticmethod
    def _send_relative_move(sender, dx: int, dy: int) -> None:
        """True relative Win32 SendInput mouse delta (required for 3D Pointer Lock in Web Minecraft)."""
        if hasattr(sender, "move_mouse_relative"):
            sender.move_mouse_relative(dx, dy)
            return
        if not _IS_WINDOWS:
            return
        try:
            from win_input import MOUSEEVENTF_MOVE, _mouse_record, _send_records
            _send_records([_mouse_record(int(dx), int(dy), 0, MOUSEEVENTF_MOVE)])
        except Exception as exc:
            logger.debug("Relative mouse move failed: %s", exc)

    @staticmethod
    def _send_mouse_btn(sender, button: str, down: bool) -> None:
        if hasattr(sender, "set_mouse_button"):
            sender.set_mouse_button(button, down)
            return
        if not _IS_WINDOWS:
            return
        try:
            from win_input import (
                MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_LEFTUP,
                MOUSEEVENTF_RIGHTDOWN,
                MOUSEEVENTF_RIGHTUP,
                _mouse_record,
                _send_records,
            )
            if button == "left":
                flag = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
            elif button == "middle":
                flag = 0x0020 if down else 0x0040  # MOUSEEVENTF_MIDDLEDOWN / UP
            else:
                flag = MOUSEEVENTF_RIGHTDOWN if down else MOUSEEVENTF_RIGHTUP
            if down:
                import win_input

                at = ctypes.wintypes.POINT()
                if win_input.make_way is not None and ctypes.windll.user32.GetCursorPos(ctypes.byref(at)):
                    win_input.clear_the_way(at.x, at.y)
            _send_records([_mouse_record(0, 0, 0, flag)])
        except Exception as exc:
            logger.debug("Mouse button %s down=%s failed: %s", button, down, exc)


def interpolate_bezier_path(
    control_points: list[Tuple[int, int]],
    steps: int = 28,
) -> list[Tuple[int, int]]:
    """De Casteljau Bezier curve interpolation for smooth drawing strokes, sliders, and orbits."""
    if len(control_points) < 2:
        return list(control_points)
    pts = [(float(x), float(y)) for x, y in control_points]
    out: list[Tuple[int, int]] = []
    n = max(2, int(steps))
    for i in range(n + 1):
        t = i / float(n)
        work = list(pts)
        while len(work) > 1:
            work = [
                (work[j][0] * (1.0 - t) + work[j + 1][0] * t, work[j][1] * (1.0 - t) + work[j + 1][1] * t)
                for j in range(len(work) - 1)
            ]
        out.append((int(round(work[0][0])), int(round(work[0][1]))))
    return out
