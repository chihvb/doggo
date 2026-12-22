"""Human Input Takeover Guard + Double-Esc Instant Cancel.

Low-level implementation (Freefall-style):

* ``WH_KEYBOARD_LL`` and ``WH_MOUSE_LL`` hooks run on a dedicated thread with a
  real message loop. They never swallow input (always CallNextHookEx).
* Every synthetic record the agent injects carries ``INPUT_TAG`` in
  ``dwExtraInfo`` (see ``win_input.py``). The hooks ignore tagged events, so the
  agent's own typing/clicking can never be mistaken for a human takeover or count
  toward Esc×2. Any *other* program's input (untagged) counts as the user's — the
  safe side.
* Esc pressed twice within 1 s cancels the active goal/plan/queue.
* A real key-down, button-down, or scroll by the user while the agent is acting
  triggers an immediate takeover: the agent pauses and releases every held key /
  button via ``release_all()``.
* Because tagged agent input is ignored by the hooks, there is no need for the
  old ``agent_acting`` grace window; ``agent_acting()`` is kept as a compatibility
  context manager that simply marks the agent as busy.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes as wintypes
import logging
import math
import sys
import threading
import time
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"

# Hook IDs
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14

# Window messages
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_XBUTTONDOWN = 0x020B
WM_XBUTTONUP = 0x020C
WM_MOUSEWHEEL = 0x020A
WM_MOUSEHWHEEL = 0x020E
WM_MOUSEMOVE = 0x0200

VK_ESCAPE = 0x1B

# Input tag stamped on every synthetic record the agent injects.
try:
    from win_input import INPUT_TAG  # type: ignore
except Exception:  # pragma: no cover - allows import on non-Windows / tests
    INPUT_TAG = 0xF0F0F0F0

HOOK_PROC = (
    ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, ctypes.wintypes.WPARAM, ctypes.wintypes.LPARAM)
    if _IS_WINDOWS and hasattr(ctypes, "WINFUNCTYPE")
    else None
)


try:
    ULONG_PTR = ctypes.wintypes.ULONG_PTR
except AttributeError:  # pragma: no cover - older Python
    ULONG_PTR = ctypes.c_void_p


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


def _win_api():
    """Private user32/kernel32 handles with 64-bit-safe signatures.

    ctypes defaults to 32-bit ints, which truncates module handles and pointers on 64-bit Windows
    and made SetWindowsHookExW fail.
    """
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOK_PROC, wintypes.HINSTANCE, wintypes.DWORD]
    user32.SetWindowsHookExW.restype = ctypes.c_void_p
    user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
    user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    user32.CallNextHookEx.restype = ctypes.c_ssize_t
    user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    return user32, kernel32


class HumanInputGuard:
    """Detects human mouse/keyboard takeover and double-Esc cancel via low-level hooks."""

    def __init__(
        self,
        on_human_takeover: Optional[Callable[[], None]] = None,
        on_double_esc: Optional[Callable[[], None]] = None,
        move_threshold_px: float = 55.0,
    ) -> None:
        self._on_human_takeover = on_human_takeover
        self._on_double_esc = on_double_esc
        self.move_threshold_px = move_threshold_px

        self._lock = threading.RLock()  # reentrant: _should_fire calls _is_agent_busy under the same lock
        self._watching = False
        self.takeover_paused = False
        self.last_human_input: float = 0.0
        self._agent_acting_depth = 0
        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._thread_id: int = 0
        self._hhk_keyboard: Optional[int] = None
        self._hhk_mouse: Optional[int] = None
        # Keep hook proc callbacks alive (GC would otherwise collect them).
        self._keyboard_proc: Optional[HOOK_PROC] = None
        self._mouse_proc: Optional[HOOK_PROC] = None
        self._last_esc_ts: float = 0.0
        self._last_cursor: Optional[Tuple[int, int]] = None

    # ------------------------------------------------------------------ API
    def set_watching(self, active: bool) -> None:
        with self._lock:
            self._watching = active
            if not active:
                self.takeover_paused = False

    def clear_takeover(self) -> None:
        with self._lock:
            self.takeover_paused = False

    @property
    def takeover_active(self) -> bool:
        """The name the game loop, the live agent and the bridge check (it did not exist before 2026-12-22, so a
        person's takeover never stopped them)."""
        return self.takeover_paused

    def suppress_for(self, seconds: float) -> None:
        """Ignore cursor MOVES for a moment (a drag, or a game re-centring the cursor under pointer lock).

        Keys, clicks and Esc twice still count: the agent's own are tagged, so any other one is the person's."""
        with self._lock:
            self._suppress_until = time.monotonic() + max(0.0, seconds)

    @contextlib.contextmanager
    def agent_acting(self, grace_sec: float = 0.0) -> None:
        """Mark the agent as busy; hooks ignore takeover while busy."""
        with self._lock:
            self._agent_acting_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._agent_acting_depth = max(0, self._agent_acting_depth - 1)

    def _is_agent_busy(self) -> bool:
        with self._lock:
            return self._agent_acting_depth > 0

    def _moves_suppressed(self) -> bool:
        with self._lock:
            return self._agent_acting_depth > 0 or getattr(self, "_suppress_until", 0.0) > time.monotonic()

    def _should_fire(self, move: bool = False) -> bool:
        with self._lock:
            return self._watching and not self.takeover_paused and not (self._moves_suppressed() if move else self._is_agent_busy())

    def start(self) -> None:
        if not _IS_WINDOWS:
            logger.debug("HumanInputGuard: non-Windows, hooks unavailable.")
            return
        if self._thread is not None:
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._hook_loop, name="human_input_guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_flag.set()
        if not _IS_WINDOWS:
            return
        user32, _ = _win_api()
        if self._hhk_keyboard is not None:
            try:
                user32.UnhookWindowsHookEx(self._hhk_keyboard)
            except Exception:
                pass
            self._hhk_keyboard = None
        if self._hhk_mouse is not None:
            try:
                user32.UnhookWindowsHookEx(self._hhk_mouse)
            except Exception:
                pass
            self._hhk_mouse = None
        if self._thread is not None:
            if self._thread_id:
                user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)  # WM_QUIT ends the message loop
            self._thread.join(timeout=1.0)
            self._thread = None

    # --------------------------------------------------------------- hook loop
    def _hook_loop(self) -> None:
        user32, kernel32 = _win_api()
        self._thread_id = int(kernel32.GetCurrentThreadId())

        def on_keyboard(n_code: int, w_param: wintypes.WPARAM, l_param: wintypes.LPARAM) -> ctypes.c_long:
            if n_code >= 0:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                except Exception:
                    info = None
                if info is not None:
                    self._handle_keyboard(w_param, info)
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        def on_mouse(n_code: int, w_param: wintypes.WPARAM, l_param: wintypes.LPARAM) -> ctypes.c_long:
            if n_code >= 0:
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                except Exception:
                    info = None
                if info is not None:
                    self._handle_mouse(w_param, info)
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        self._keyboard_proc = HOOK_PROC(on_keyboard)
        self._mouse_proc = HOOK_PROC(on_mouse)
        self._hhk_keyboard = user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._keyboard_proc, kernel32.GetModuleHandleW(None), 0
        )
        self._hhk_mouse = user32.SetWindowsHookExW(
            WH_MOUSE_LL, self._mouse_proc, kernel32.GetModuleHandleW(None), 0
        )
        if not self._hhk_keyboard or not self._hhk_mouse:
            logger.error(
                "HumanInputGuard: input hooks not installed (Windows error %s). Esc twice and mouse pause will NOT work.",
                ctypes.get_last_error(),
            )
            return

        msg = wintypes.MSG()
        while not self._stop_flag.is_set():
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret == 0:  # WM_QUIT
                break
            if ret < 0:  # error
                logger.warning("HumanInputGuard: message loop failed (-1); stopping as if Esc×2.")
                self._post_double_esc()
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    # ------------------------------------------------------------ event handling
    def _tagged(self, extra: int) -> bool:
        try:
            return int(extra) == int(INPUT_TAG)
        except Exception:
            return False

    def _handle_keyboard(self, w_param: int, info: _KBDLLHOOKSTRUCT) -> None:
        # Ignore the agent's own tagged input.
        if self._tagged(info.dwExtraInfo):
            return
        is_down = w_param in (WM_KEYDOWN, WM_SYSKEYDOWN)
        is_up = w_param in (WM_KEYUP, WM_SYSKEYUP)
        vk = int(info.vkCode)

        if vk == VK_ESCAPE:
            if is_down:
                self._on_esc_press()
            return

        if is_down:
            self._note_human()
        if is_down and self._should_fire():
            logger.info("Human keyboard takeover detected (vk=%s) — pausing agent.", vk)
            self._begin_takeover()

    def _on_esc_press(self, _event: Optional[object] = None) -> None:
        now = time.monotonic()
        if self._is_agent_busy():
            # Still reset the timestamp so a busy-agent Esc doesn't prime a later double.
            self._last_esc_ts = now
            return
        if now - self._last_esc_ts <= 1.0:
            self._last_esc_ts = 0.0
            self._post_double_esc()
        else:
            self._last_esc_ts = now

    def _handle_mouse(self, w_param: int, info: _MSLLHOOKSTRUCT) -> None:
        # Ignore the agent's own tagged input.
        if self._tagged(info.dwExtraInfo):
            return
        is_down = w_param in (
            WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN, WM_XBUTTONDOWN
        )
        is_scroll = w_param in (WM_MOUSEWHEEL, WM_MOUSEHWHEEL)
        if w_param == WM_MOUSEMOVE:
            # Cursor drift from the agent's own moves is tagged and ignored above.
            pos = (int(info.pt.x), int(info.pt.y))
            with self._lock:
                last = self._last_cursor
                self._last_cursor = pos
            if info.flags & 0x01:  # LLMHF_INJECTED: software moved the cursor (a game re-centring it), not a hand
                return
            if last is not None and last != pos:
                self._note_human(move=True)
            if last is not None and self._should_fire(move=True):
                dist = math.hypot(pos[0] - last[0], pos[1] - last[1])
                if dist >= self.move_threshold_px:
                    logger.info("Human mouse takeover detected (%.0fpx move) — pausing agent.", dist)
                    self._begin_takeover()
            return
        if is_down or is_scroll:
            self._note_human()
        if (is_down or is_scroll) and self._should_fire():
            logger.info("Human input takeover detected (msg=0x%X) — pausing agent.", w_param)
            self._begin_takeover()

    def _on_any_key(self, event: object) -> None:
        """Backwards-compatible keyboard-event entry used by older call sites/tests."""
        event_type = getattr(event, "event_type", "")
        name = str(getattr(event, "name", "") or "").lower()
        if event_type != "down":
            return
        if name == "esc":
            self._on_esc_press(event)
            return
        # Ignore assistant control hotkeys and modifier holds.
        if name in {
            "f7", "f8", "f9", "f10",
            "ctrl", "alt", "shift", "win", "windows",
            "left ctrl", "right ctrl", "left alt", "right alt",
            "left shift", "right shift", "left windows", "right windows",
        }:
            return
        if self._should_fire():
            logger.info("Human keyboard takeover detected ('%s') — pausing agent.", name)
            self._begin_takeover()

    def _note_human(self, move: bool = False) -> None:
        """Remember when the person last touched the mouse or keyboard (untagged input while the agent is idle).

        A pause lasts until a few seconds after the LAST input, not the first, so the agent never cuts in
        while someone is still typing or moving the mouse."""
        if not (self._moves_suppressed() if move else self._is_agent_busy()):
            self.last_human_input = time.monotonic()

    def _begin_takeover(self) -> None:
        with self._lock:
            if self.takeover_paused:
                return
            self.takeover_paused = True
        # Release everything the agent holds so no key/button stays down.
        try:
            from win_input import default_sender  # type: ignore

            released = default_sender.release_all() if default_sender is not None else []
            logger.info("Takeover released held keys/buttons: %s", released)
        except Exception as exc:
            logger.debug("release_all during takeover failed: %s", exc)
        if self._on_human_takeover is not None:
            try:
                self._on_human_takeover()
            except Exception:
                pass

    def _post_double_esc(self) -> None:
        logger.info("Double-Esc detected: cancelling active task/plan.")
        if self._on_double_esc is not None:
            try:
                self._on_double_esc()
            except Exception:
                pass
        # Release held keys on cancel too.
        try:
            from win_input import default_sender  # type: ignore

            default_sender.release_all() if default_sender is not None else None
        except Exception:
            pass


def _noop() -> None:
    pass


# Backwards-compatible module-level helpers used by some older call sites.
def start_guard(*_a, **_k) -> None:
    pass


def stop_guard(*_a, **_k) -> None:
    pass
