"""Low-level Win32 input sender for the agent.

Design goals (from the Freefall comparison, ported to Python):

* Every synthetic SendInput record is stamped with ``INPUT_TAG`` in
  ``dwExtraInfo`` so the low-level hooks (``human_guard.py``) ignore the
  agent's own input and never treat it as a human takeover or Esc×2.
* Held keys/buttons are tracked so ``release_all()`` / ``let_go()`` can
  guarantee nothing stays down on stop, takeover, or a cut-short batch.
* Typing goes one character per SendInput call with a 15 ms gap
  (Freefall public #939: bursts drop/repeat characters; a full 15 ms pause
  at every length is exact). CR LF is one Return. Mapping uses
  ``VkKeyScanExW`` on the foreground keyboard layout so backslashes and
  locale-specific punctuation type correctly.
* ``modifier_guard()`` refuses to type/drive while the user holds a
  modifier the agent isn't holding itself.
* ``require_on_target()`` keeps every point/press inside the bound target
  window (Private/single-app mode) before anything is sent.

This module does NOT move the real cursor unless asked; background-style
UIA/window-message input stays in ``win_bridge.py``.
"""

from __future__ import annotations

import ctypes
import logging
import math
import time
from typing import Callable, List, Optional, Set, Tuple

import sys

# Mirror of schemas.INPUT_TAG so this module can be imported standalone.
INPUT_TAG = 0xF0F0F0F0

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"


# ---------------------------------------------------------------------------
# Win32 constants
# ---------------------------------------------------------------------------
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_EXTENDEDKEY = 0x0001

VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_LWIN = 0x5B
VK_RWIN = 0x5C

MODIFIER_VKS = [VK_LSHIFT, VK_RSHIFT, VK_LCONTROL, VK_RCONTROL, VK_LMENU, VK_RMENU, VK_LWIN, VK_RWIN]

MAPVK_VK_TO_VSC = 0

VK_RETURN = 0x0D
VK_ESCAPE = 0x1B
VK_BACK = 0x08
VK_TAB = 0x09
VK_SPACE = 0x20
VK_DELETE = 0x2E

EXTENDED_VKS = {
    VK_RSHIFT, VK_RCONTROL, VK_RMENU, VK_RWIN,
    0x21, 0x22, 0x23, 0x24,  # PgUp, PgDn, End, Home
    0x25, 0x26, 0x27, 0x28,  # arrows
    0x2D, 0x2E,              # Insert, Delete
    0x90,                    # NumLock
}

VK_NAME_MAP: dict[str, int] = {
    "backspace": VK_BACK, "tab": VK_TAB, "enter": VK_RETURN, "return": VK_RETURN,
    "shift": VK_LSHIFT, "ctrl": VK_LCONTROL, "control": VK_LCONTROL,
    "alt": VK_LMENU, "menu": VK_LMENU, "win": VK_LWIN, "windows": VK_LWIN,
    "space": VK_SPACE, "escape": VK_ESCAPE, "esc": VK_ESCAPE,
    "delete": VK_DELETE, "insert": 0x2D, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "up": 0x26, "down": 0x28,
    "left": 0x25, "right": 0x27,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x74,
    "f5": 0x75, "f6": 0x76, "f7": 0x77, "f8": 0x78, "f9": 0x79, "f10": 0x7A,
}

# Keys held long enough for HTML5 canvas games (2048, Minecraft Classic) that
# sample keyboard state per frame.
_HOLD_KEYS = {"w", "a", "s", "d", "space", "up", "down", "left", "right", "shift"}
_HOLD_SECONDS_MOVE = 0.42
_HOLD_SECONDS_CHAR = 0.30
_HOLD_SECONDS_KEY = 0.14
_HOLD_SECONDS_CHORD = 0.12

# One character per SendInput call, 15 ms gap between characters (Freefall #939).
TYPE_GAP_MS = 15
MAX_DRIVE_TYPE_CHARS = 1000


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


class WinInputError(Exception):
    pass


def _dword_ptr(value: int) -> ctypes.POINTER(ctypes.c_ulong):
    # dwExtraInfo carries the number itself, not the address of a variable holding it.
    return ctypes.cast(ctypes.c_void_p(value), ctypes.POINTER(ctypes.c_ulong))


def _send_records(records: List[INPUT]) -> int:
    """Send a batch of INPUT records; return how many Windows accepted."""
    if not records:
        return 0
    user32 = ctypes.windll.user32
    user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = ctypes.c_uint
    # SendInput expects a pointer to an array of INPUT, not a Python list.
    arr = (INPUT * len(records))(*records)
    n = user32.SendInput(len(records), arr, ctypes.sizeof(INPUT))
    return int(n)


def _key_record(vk: int, scan: int, flags: int, extra: int = INPUT_TAG) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(
            ki=_KEYBDINPUT(
                wVk=ctypes.c_ushort(vk),
                wScan=ctypes.c_ushort(scan),
                dwFlags=ctypes.c_ulong(flags),
                time=ctypes.c_ulong(0),
                dwExtraInfo=_dword_ptr(extra),
            )
        ),
    )


def _mouse_record(dx: int, dy: int, data: int, flags: int, extra: int = INPUT_TAG) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        union=_INPUT_UNION(
            mi=_MOUSEINPUT(
                dx=ctypes.c_long(dx),
                dy=ctypes.c_long(dy),
                mouseData=ctypes.c_ulong(data),
                dwFlags=ctypes.c_ulong(flags),
                time=ctypes.c_ulong(0),
                dwExtraInfo=_dword_ptr(extra),
            )
        ),
    )


# Set while the dog is on the screen. Called with the point before the agent clicks, drags or scrolls there, so that the dog
# never catches a click meant for the app behind him.
make_way: Optional[Callable[[int, int], None]] = None


def clear_the_way(x: int, y: int) -> None:
    if make_way is not None:
        try:
            make_way(int(x), int(y))
        except Exception:  # noqa: BLE001 - never lose a click over the dog
            pass


class WinInputSender:
    """Send low-level input stamped with INPUT_KEYBOARD/INPUT_MOUSE tag.

    Tracks what the agent holds so release_all/let_go always lets go.
    """

    def __init__(self) -> None:
        self._held_keys: Set[int] = set()
        self._held_buttons: Set[str] = set()
        self._lock = __import__("threading").Lock()

    # ------------------------------------------------------------------ keys
    def _vk_scan(self, key: str) -> Tuple[int, int, bool]:
        """Resolve a key name to (vk, scan, extended). Uses VkKeyScanExW for
        printable chars so punctuation follows the foreground layout."""
        if key == " ":
            k = "space"
        else:
            k = key.strip().lower()
        if k in VK_NAME_MAP:
            vk = VK_NAME_MAP[k]
            scan = int(ctypes.windll.user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC) or 0)
            return vk, scan, vk in EXTENDED_VKS
        if len(k) == 1 and k.isprintable():
            # VkKeyScanExW on the foreground thread's layout.
            hk = ctypes.windll.user32.GetKeyboardLayout(
                ctypes.windll.user32.GetWindowThreadProcessId(
                    ctypes.windll.user32.GetForegroundWindow(), None
                )
            )
            units = ctypes.create_unicode_buffer(2)
            units.value = k
            result = int(ctypes.windll.user32.VkKeyScanExW(ctypes.c_ushort(ord(k)), hk))
            vk = result & 0xFF
            shift = (result >> 8) & 0xFF
            scan = int(ctypes.windll.user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC) or 0)
            extended = vk in EXTENDED_VKS
            # Note: shift state is applied by the caller pressing shift separately if needed.
            return vk, scan, extended
        raise WinInputError(f"Unknown key: {key!r}")

    def press_key(self, key: str) -> None:
        vk, scan, extended = self._vk_scan(key)
        flags = KEYEVENTF_SCANCODE if scan else 0
        if extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        rec = _key_record(vk, scan, flags)
        if _send_records([rec]) < 1:
            raise WinInputError("SendInput rejected key press")
        with self._lock:
            self._held_keys.add(vk)

    def release_key(self, key: str) -> None:
        vk, scan, extended = self._vk_scan(key)
        flags = KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP if scan else KEYEVENTF_KEYUP
        if extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        rec = _key_record(vk, scan, flags)
        if _send_records([rec]) < 1:
            raise WinInputError("SendInput rejected key release")
        with self._lock:
            self._held_keys.discard(vk)

    def _hold_seconds(self, keys: List[str]) -> float:
        if len(keys) > 1:
            return _HOLD_SECONDS_CHORD
        key = keys[0] if keys else ""
        if key in _HOLD_KEYS:
            return _HOLD_SECONDS_MOVE
        if len(key) == 1:
            return _HOLD_SECONDS_CHAR
        return _HOLD_SECONDS_KEY

    def hotkey(self, keys: List[str]) -> None:
        """Press a chord (all down, then all up in reverse). Single game keys
        are held long enough to register in canvas games."""
        keys = [str(k).strip().lower() for k in keys if str(k).strip()]
        if not keys:
            raise WinInputError("Empty hotkey list")
        if len(keys) == 1:
            self.press_key(keys[0])
            time.sleep(self._hold_seconds(keys))
            self.release_key(keys[0])
            return
        # Press modifiers first, then the main key, release in reverse.
        for k in keys:
            self.press_key(k)
        time.sleep(_HOLD_SECONDS_CHORD)
        for k in reversed(keys):
            self.release_key(k)

    def type_text(self, text: str, gap_ms: int = TYPE_GAP_MS, max_chars: int = MAX_DRIVE_TYPE_CHARS) -> None:
        """Type text one character per SendInput call with a gap between chars.

        CR LF collapses to one Return. Each character is mapped via
        VkKeyScanExW on the foreground layout. Grapheme clusters (emoji flags,
        ZWJ, combining accents) go out over several calls — matching Freefall.
        """
        if not text:
            return
        if len(text) > max_chars:
            raise WinInputError(f"Drive type refused: {len(text)} chars > {max_chars} max")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        for ch in text:
            if ch == "\n":
                self.press_key("return")
                self.release_key("return")
            elif ch == "\t":
                self.press_key("tab")
                self.release_key("tab")
            else:
                # Proper Win32 KEYEVENTF_UNICODE: wVk MUST be 0, wScan is the UTF-16 code unit.
                # Works identically across QWERTY, AZERTY, Arabic, spaces, accents, and emojis.
                utf16 = ch.encode("utf-16-le")
                records: List[INPUT] = []
                for idx in range(0, len(utf16), 2):
                    unit = int.from_bytes(utf16[idx : idx + 2], "little")
                    records.append(_key_record(0, unit, KEYEVENTF_UNICODE))
                    records.append(_key_record(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
                if _send_records(records) < len(records):
                    raise WinInputError(f"SendInput rejected unicode char {ch!r}")
            if gap_ms:
                time.sleep(gap_ms / 1000.0)

    def press_key_sequence(
        self,
        keys: List[str],
        interval_ms: int = 55,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> int:
        """Press a sequence of individual keys/chords rapidly with tagged SendInput."""
        sent = 0
        for raw in keys:
            if should_abort is not None and should_abort():
                break
            token = str(raw).strip()
            if not token:
                continue
            parts = [p.strip().lower() for p in token.split("+") if p.strip()]
            if not parts:
                continue
            self.hotkey(parts)
            sent += 1
            if interval_ms > 0:
                time.sleep(interval_ms / 1000.0)
        return sent

    # ----------------------------------------------------------------- mouse
    def _to_abs(self, x: int, y: int) -> Tuple[int, int]:
        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        vy = user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
        vw = max(1, user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = max(1, user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        ax = max(0, min(65535, int(round((x - vx) * 65535.0 / max(1, vw - 1)))))
        ay = max(0, min(65535, int(round((y - vy) * 65535.0 / max(1, vh - 1)))))
        return ax, ay

    def move_mouse(self, x: int, y: int) -> None:
        ax, ay = self._to_abs(x, y)
        flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        rec = _mouse_record(ax, ay, 0, flags)
        if _send_records([rec]) < 1:
            raise WinInputError("SendInput rejected mouse move")

    def click_mouse(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        down = MOUSEEVENTF_LEFTDOWN if button == "left" else (MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_MIDDLEDOWN)
        up = MOUSEEVENTF_LEFTUP if button == "left" else (MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_MIDDLEUP)
        with self._lock:
            self._held_buttons.add(button)
        ax, ay = self._to_abs(x, y)
        clear_the_way(x, y)
        self.move_mouse(x, y)
        rec_down = _mouse_record(ax, ay, 0, down | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
        _send_records([rec_down])
        time.sleep(0.04)
        rec_up = _mouse_record(ax, ay, 0, up | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
        _send_records([rec_up])
        with self._lock:
            self._held_buttons.discard(button)
        if double:
            time.sleep(0.06)
            rec_down2 = _mouse_record(x, y, 0, down | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
            _send_records([rec_down2])
            time.sleep(0.06)
            rec_up2 = _mouse_record(x, y, 0, up | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
            _send_records([rec_up2])

    def drag_mouse(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.35) -> None:
        clear_the_way(x1, y1)
        self.move_mouse(x1, y1)
        time.sleep(0.05)
        down = MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        rec_down = _mouse_record(x1, y1, 0, down)
        _send_records([rec_down])
        with self._lock:
            self._held_buttons.add("left")
        time.sleep(0.06)
        steps = max(1, int(duration / 0.006))
        for i in range(1, steps + 1):
            t = i / float(steps)
            ix = int(round(x1 + (x2 - x1) * t))
            iy = int(round(y1 + (y2 - y1) * t))
            self.move_mouse(ix, iy)
            time.sleep(max(0.006, duration / steps))
        time.sleep(0.05)
        up = MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        rec_up = _mouse_record(x2, y2, 0, up)
        _send_records([rec_up])
        with self._lock:
            self._held_buttons.discard("left")

    def scroll_mouse(self, delta: int, x: Optional[int] = None, y: Optional[int] = None) -> None:
        if x is not None and y is not None:
            clear_the_way(x, y)
            self.move_mouse(x, y)
        data = delta
        flags = MOUSEEVENTF_WHEEL | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
        rec = _mouse_record(x or 0, y or 0, data, flags)
        _send_records([rec])

    # ----------------------------------------------------------------- guards
    def modifier_guard(self) -> None:
        """Refuse to type/drive while the user holds Shift/Ctrl/Alt/Win that
        the agent is not holding itself."""
        user32 = ctypes.windll.user32
        with self._lock:
            agent_holds = set(self._held_keys)
        for vk in MODIFIER_VKS:
            if vk in agent_holds:
                continue
            if int(user32.GetAsyncKeyState(vk)) < 0:
                raise WinInputError("Release Shift, Ctrl, Alt and Win before the agent types/drives")

    def release_all(self) -> List[str]:
        """Release every key/button the agent holds. Returns names released."""
        names: List[str] = []
        with self._lock:
            held_keys = list(self._held_keys)
            held_buttons = list(self._held_buttons)
        name_by_vk = {v: n for n, v in VK_NAME_MAP.items()}
        for vk in held_keys:
            try:
                # Send keyup with scan code
                scan = int(ctypes.windll.user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC) or 0)
                flags = KEYEVENTF_KEYUP | KEYEVENTF_SCANCODE if scan else KEYEVENTF_KEYUP
                if vk in EXTENDED_VKS:
                    flags |= 0x0001
                rec = _key_record(vk, scan, flags)
                _send_records([rec])
                names.append(name_by_vk.get(vk, f"vk{vk}"))
            except Exception:
                logger.debug("release_all failed for vk %s", vk)
        for btn in held_buttons:
            up = MOUSEEVENTF_LEFTUP if btn == "left" else (MOUSEEVENTF_RIGHTUP if btn == "right" else MOUSEEVENTF_MIDDLEUP)
            rec = _mouse_record(0, 0, 0, up | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
            _send_records([rec])
            names.append(btn)
        with self._lock:
            self._held_keys.clear()
            self._held_buttons.clear()
        return names

    def let_go(self) -> List[str]:
        """Alias for release_all (Freefall terminology)."""
        return self.release_all()

    def held(self) -> List[str]:
        with self._lock:
            name_by_vk = {v: n for n, v in VK_NAME_MAP.items()}
            return [name_by_vk.get(v, f"vk{v}") for v in self._held_keys] + list(self._held_buttons)


# Module-level default sender so win_bridge can use one shared instance.
default_sender = WinInputSender() if _IS_WINDOWS else None  # type: ignore[assignment]


def require_on_target(
    sender: WinInputSender,
    get_foreground_hwnd: Callable[[], int],
    window_from_point: Callable[[int, int], int],
    target_hwnd: int,
    target_pid: int,
    target_start_time: float,
    x: int,
    y: int,
    kind: str = "press",
) -> None:
    """Require that (x, y) and the foreground window belong to the bound target
    instance (pid + start time). Raises WinInputError if off-target.

    This is the Python equivalent of Freefall's owned_by() / require_on_target().
    """
    import ctypes.wintypes as wintypes

    if kind in {"press", "move", "drag"}:
        # The point under the cursor must belong to the target window (root ancestor or same PID).
        try:
            hit = int(window_from_point(int(x), int(y)))
        except Exception:
            hit = 0
        hit_ok = (hit == target_hwnd)
        if not hit_ok and hit:
            try:
                GA_ROOT = 2
                root_hit = int(ctypes.windll.user32.GetAncestor(hit, GA_ROOT) or 0)
                if root_hit == target_hwnd:
                    hit_ok = True
                elif target_pid:
                    h_pid = wintypes.DWORD(0)
                    ctypes.windll.user32.GetWindowThreadProcessId(root_hit or hit, ctypes.byref(h_pid))
                    if h_pid.value == target_pid:
                        hit_ok = True
            except Exception:
                pass
        if not hit_ok:
            raise WinInputError(
                f"Off-target {kind}: window under point is hwnd {hit}, expected target {target_hwnd}"
            )
    # The foreground window must be the target instance (same pid + start time).
    front = int(get_foreground_hwnd() or 0)
    if front != target_hwnd:
        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(front, ctypes.byref(pid))
        start = _process_start_time(pid.value) if pid.value else 0.0
        if not (pid.value == target_pid and abs(start - target_start_time) < 0.01):
            raise WinInputError(
                f"Off-target {kind}: foreground is '{_window_title(front)}' (hwnd {front}, pid {pid.value}), "
                f"expected target hwnd {target_hwnd} pid {target_pid}"
            )


def _process_start_time(pid: int) -> float:
    try:
        import ctypes.wintypes as wintypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x00040000 | 0x00000010, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_QUERY_INFORMATION
        if not handle:
            return 0.0
        try:
            creation = wintypes.FILETIME()
            dummy = wintypes.FILETIME()
            if kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(dummy), ctypes.byref(dummy), ctypes.byref(dummy)):
                # FILETIME is 100-nanosecond intervals since 1601-01-01.
                return creation.dwLowDateTime | (creation.dwHighDateTime << 32)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return 0.0


def _window_title(hwnd: int) -> str:
    try:
        buf = ctypes.create_unicode_buffer(256)
        if ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256):
            return buf.value
    except Exception:
        pass
    return ""
