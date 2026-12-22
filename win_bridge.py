"""First-principles Windows bridge: native C++ IUIAutomation FindAll, ElementFromPoint, 4x cursor zoom, and Win32 window control."""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import hashlib
import io
import logging
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app_paths import APP_NAME
from browser_dom import BrowserDOMClient, is_chromium_window
from surface_context import classify_surface
from schemas import (
    ActionType,
    BoundingBox,
    BrowserDOMElement,
    Decision,
    ScreenSnapshot,
    UIElement,
    WindowInfo,
    INPUT_TAG,
    is_titlebar_close_element,
)
from win_input import (
    WinInputError,
    WinInputSender,
    default_sender,
    require_on_target,
    _process_start_time,
)

logger = logging.getLogger(__name__)

# Win32 constants
IS_WINDOWS = sys.platform == "win32"
SW_MINIMIZE = 6
SW_MAXIMIZE = 3
SW_SHOW = 5
SW_RESTORE = 9
WM_CLOSE = 0x0010
VK_MENU = 0x12
KEYEVENTF_KEYUP = 0x0002

# Native Windows UIA ControlType IDs
UIA_CONTROL_TYPE_MAP = {
    50000: "Button",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50007: "ListItem",
    50011: "MenuItem",
    50013: "RadioButton",
    50016: "Spinner",  # number boxes
    50019: "TabItem",
    50024: "TreeItem",
    50029: "DataItem",
    50031: "SplitButton",
}
INTERACTIVE_CONTROL_TYPES = set(UIA_CONTROL_TYPE_MAP.values()) | {"Document", "Slider", "MenuBar"}

# UIA Property IDs for fast cached FindAll
UIA_NamePropertyId = 30005
UIA_ControlTypePropertyId = 30003
UIA_BoundingRectanglePropertyId = 30001
UIA_IsEnabledPropertyId = 30010
UIA_IsOffscreenPropertyId = 30022
UIA_AutomationIdPropertyId = 30011
UIA_IsPasswordPropertyId = 30019
UIA_SelectionItemIsSelectedPropertyId = 30079
UIA_ToggleToggleStatePropertyId = 30086
UIA_ValueValuePropertyId = 30045
UIA_IsSelectionItemPatternAvailablePropertyId = 30036
UIA_IsTogglePatternAvailablePropertyId = 30041
UIA_InvokePatternId = 10000
UIA_ValuePatternId = 10002
UIA_ScrollPatternId = 10004
UIA_ExpandCollapsePatternId = 10005
UIA_SelectionItemPatternId = 10010
UIA_TogglePatternId = 10015
TreeScope_Descendants = 4


def enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_AGENT_OVERLAY_TITLES = {
    APP_NAME,  # the app's own window: it holds the button that approves a risky action
    "Program Manager",
    "Windows Input Experience",
    "GeminiLiveAvatarOverlay",
    "GeminiLiveTextChat",
    "DoggoScreenHUD",
    "WinLiveDogAvatarOverlay",
    "WinLiveTextChat",
    "WinLiveTennisBall",
}
# Agent-owned floating windows only (never the real app the user is working in).
_AGENT_OVERLAY_WINDOW_TITLES = {
    APP_NAME,
    "GeminiLiveAvatarOverlay",
    "GeminiLiveTextChat",
    "DoggoScreenHUD",
    "WinLiveDogAvatarOverlay",
    "WinLiveTextChat",
    "WinLiveTennisBall",
}
_PLACEHOLDER_WINDOW_TITLES = {"", "(unknown)", "(untitled)", "(untitled) - "}
# Titles that are real screens but never a usable "last app window" to fall back to.
_NON_TARGET_WINDOW_TITLES = _PLACEHOLDER_WINDOW_TITLES | {"Desktop", "Program Manager"}


def resolve_input_window_title(snapshot_title: str, last_target_title: str = "") -> str:
    """Real app window that should own synthetic input for a snapshot.

    If the snapshot itself captured one of our own floating overlays (or no real window), fall
    back to the last real app window the agent acted on; otherwise keep the snapshot's window.
    """
    title = (snapshot_title or "").strip()
    if title in _AGENT_OVERLAY_WINDOW_TITLES or title in _PLACEHOLDER_WINDOW_TITLES:
        return (last_target_title or "").strip()
    return title


def _find_window_by_exact_title(
    title: str, windows: Optional[List[WindowInfo]] = None
) -> Optional[WindowInfo]:
    """Find the open window whose (locale-folded) title equals `title`; None when stale/unknown."""
    tf = _fold_text(title)
    if not tf:
        return None
    wins = list_open_windows() if windows is None else windows
    for w in wins:
        if _fold_text(w.title) == tf:
            return w
    return None


def _is_window_cloaked(hwnd: int) -> bool:
    """True for DWM-cloaked windows (suspended UWP apps, hidden virtual-desktop windows)."""
    try:
        cloaked = ctypes.c_int(0)
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            int(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def list_open_windows() -> List[WindowInfo]:
    """Fast Win32 EnumWindows listing of all visible, non-cloaked, titled top-level windows.

    Each entry carries the owning pid and process creation time so input can be
    bound to the exact window instance (hwnd + pid + start_time) rather than
    fragile title text.
    """
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    windows: List[WindowInfo] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
                if title and title not in _AGENT_OVERLAY_TITLES and not _is_window_cloaked(int(hwnd)):
                    is_min = bool(user32.IsIconic(hwnd))
                    pid = _window_process_pid(int(hwnd))
                    start_time = _process_start_time(pid) if pid else 0.0
                    windows.append(
                        WindowInfo(hwnd=int(hwnd), title=title, is_minimized=is_min, pid=pid, start_time=start_time)
                    )
        return True

    try:
        user32.EnumWindows(_cb, 0)
    except Exception:
        pass
    return windows


def excluded_area_mask(layers: List[Tuple[Tuple[int, int, int, int], bool]], size: Tuple[int, int]) -> Optional[Image.Image]:
    """Mask (255 = hide) of the screen parts where an excluded window is the one on top.

    `layers`: (box, excluded) per window, topmost first. Before, the whole rectangle of an excluded window
    was hidden even when another window covered it, so WhatsApp open behind Chrome blacked out Chrome.
    """
    if not any(ex for _, ex in layers):
        return None
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for (x1, y1, x2, y2), excluded in reversed(layers):  # bottom first, so upper windows paint over lower ones
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(size[0], x2), min(size[1], y2)
        if x2 > x1 and y2 > y1:
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=255 if excluded else 0)
    return mask if mask.getbbox() else None


def _window_process_pid(hwnd: int) -> int:
    """Owning process id for a window, or 0."""
    try:
        import ctypes.wintypes as wintypes

        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Window / app matching + robust foreground activation
# ---------------------------------------------------------------------------

def _fold_text(value: str) -> str:
    """Lowercase, strip accents and collapse whitespace for locale-tolerant matching."""
    text = unicodedata.normalize("NFKD", (value or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip()


def _strip_exe_stem(value: str) -> str:
    base = (value or "").strip().strip('"').replace("/", "\\").rsplit("\\", 1)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base.strip()


# (alias keys, executable stems, window-title keywords) — covers English + French Windows UI.
_APP_GROUPS: List[Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = [
    (("chrome", "google chrome", "chromium", "navigateur chrome"),
     ("chrome", "chromium"), ("google chrome",)),
    (("edge", "msedge", "microsoft edge"), ("msedge",), ("microsoft edge",)),
    (("firefox", "mozilla firefox"), ("firefox",), ("mozilla firefox", "firefox")),
    (("brave", "brave browser"), ("brave",), ("brave",)),
    (("opera",), ("opera",), ("opera",)),
    (("vivaldi",), ("vivaldi",), ("vivaldi",)),
    (("notepad", "bloc-notes", "bloc notes", "notepad++"),
     ("notepad", "notepad++"), ("bloc-notes", "notepad")),
    (("explorer", "file explorer", "explorateur", "explorateur de fichiers", "windows explorer"),
     ("explorer",), ("explorateur de fichiers", "file explorer")),
    (("paint", "mspaint", "ms paint", "paint.net"),
     ("mspaint", "paintdotnet"), ("paint", "paint 3d")),
    (("word", "microsoft word", "winword"), ("winword",), ("microsoft word",)),
    (("excel", "microsoft excel"), ("excel",), ("microsoft excel",)),
    (("powerpoint", "microsoft powerpoint", "powerpnt"),
     ("powerpnt",), ("microsoft powerpoint", "powerpoint")),
    (("outlook", "microsoft outlook"), ("outlook",), ("microsoft outlook", "outlook")),
    (("vscode", "vs code", "visual studio code"), ("code",), ("visual studio code",)),
    (("opencode", "open code"), ("opencode",), ("opencode",)),
    (("terminal", "windows terminal"), ("windowsterminal", "wt"),
     ("windows terminal", "terminal")),
    (("cmd", "command prompt", "invite de commandes"), ("cmd",),
     ("invite de commandes", "command prompt")),
    (("powershell", "windows powershell"), ("powershell", "pwsh"),
     ("windows powershell", "powershell")),
    (("settings", "parametres", "windows settings"),
     ("systemsettings",), ("parametres", "settings")),
    (("calculator", "calc", "calculatrice"),
     ("calculatorapp", "calc", "calculator", "calculatorplus"), ("calculatrice", "calculator")),
    (("task manager", "gestionnaire des taches", "taskmgr"),
     ("taskmgr",), ("gestionnaire des taches", "task manager")),
    (("steam",), ("steam",), ("steam",)),
    (("discord",), ("discord",), ("discord",)),
    (("spotify",), ("spotify",), ("spotify",)),
    (("whatsapp",), ("whatsapp",), ("whatsapp",)),
    (("telegram",), ("telegram",), ("telegram",)),
    (("vlc",), ("vlc",), ("vlc",)),
    (("obs", "obs studio"), ("obs64", "obs32"), ("obs studio",)),
    (("zoom",), ("zoom",), ("zoom",)),
    (("teams", "microsoft teams"), ("ms-teams", "teams"), ("microsoft teams",)),
    (("slack",), ("slack",), ("slack",)),
    (("photos",), ("photos", "microsoft.photos"), ("photos",)),
    (("store", "microsoft store"), ("winstore.app", "store"), ("microsoft store",)),
    (("clock", "horloge"), ("clockapp", "clock"), ("horloge", "clock")),
    (("calendar", "calendrier"), ("calendarapp", "calendar"), ("calendrier", "calendar")),
    (("mail", "courrier"), ("hxoutlook", "olk"), ("courrier",)),
]

_BROWSER_EXES = {"chrome", "chromium", "msedge", "firefox", "brave", "opera", "vivaldi", "librewolf", "waterfox"}
_BROWSER_TITLE_KEYWORDS = (
    "google chrome", "microsoft edge", "mozilla firefox", "brave", "opera", "vivaldi", "chromium", "firefox",
)

_URL_TLDS = {
    "com", "org", "net", "io", "app", "dev", "ai", "co", "edu", "gov", "fr", "uk", "de", "es", "it",
    "be", "ch", "ca", "nl", "pl", "ru", "in", "jp", "cn", "br", "au", "se", "no", "dk", "fi", "pt",
    "ro", "ma", "tn", "dz", "info", "xyz", "gg", "tv", "me", "site", "online", "store", "tech",
    "live", "cloud", "page", "link", "ly", "eu", "us", "to", "so", "sh", "pro", "tools",
}
_EXECUTABLE_EXTS = {
    ".exe", ".lnk", ".bat", ".cmd", ".com", ".msi", ".msc", ".ps1", ".scr", ".cpl",
    ".appref-ms", ".vbs", ".jar", ".py", ".pyw",
}

_PROCESS_STEM_CACHE: Dict[Tuple[int, int], str] = {}
_PROCESS_STEM_CACHE_LOCK = threading.Lock()


def _window_process_stem(hwnd: int) -> str:
    """Lowercase executable stem (e.g. 'chrome') owning hwnd, cached per (hwnd, pid)."""
    if sys.platform != "win32":
        return ""
    try:
        import ctypes.wintypes as wintypes

        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        key = (int(hwnd), int(pid.value))
        with _PROCESS_STEM_CACHE_LOCK:
            if key in _PROCESS_STEM_CACHE:
                return _PROCESS_STEM_CACHE[key]
        stem = ""
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.QueryFullProcessImageNameW.argtypes = [
                ctypes.c_void_p, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
            if handle:
                try:
                    buf = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(len(buf))
                    if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        stem = os.path.splitext(os.path.basename(buf.value))[0].lower()
                finally:
                    kernel32.CloseHandle(handle)
        except Exception:
            stem = ""
        if not stem:
            try:
                import psutil  # type: ignore

                stem = os.path.splitext(psutil.Process(int(pid.value)).name())[0].lower()
            except Exception:
                stem = ""
        with _PROCESS_STEM_CACHE_LOCK:
            if len(_PROCESS_STEM_CACHE) > 512:
                _PROCESS_STEM_CACHE.clear()
            _PROCESS_STEM_CACHE[key] = stem
        return stem
    except Exception:
        return ""


def _app_group_for(token: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    token = _fold_text(token)
    for keys, exes, title_kws in _APP_GROUPS:
        if token in keys or token in exes:
            return exes, title_kws
    return (), ()


def _keyword_in_text(keyword: str, text: str) -> bool:
    """Word-boundary substring match (so 'code' does not match 'opencode' or 'edge' match 'knowledge')."""
    if not keyword or not text:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])", text) is not None


def match_windows(query: str, windows: Optional[List[WindowInfo]] = None) -> List[WindowInfo]:
    """Rank open windows against a title fragment or app/alias name (e.g. 'Chrome', 'notepad.exe', 'Paramètres').

    Ties keep z-order (topmost first). Non-minimized windows get a tiny bonus inside the same tier.
    """
    q_raw = (query or "").strip().strip('"')
    if not q_raw:
        return []
    if windows is None:
        windows = list_open_windows()
    q = _fold_text(q_raw)
    q_stem = _strip_exe_stem(q_raw)
    group_exes, group_title_kws = _app_group_for(q_stem if q_stem else q)
    if not group_exes and q != q_stem:
        group_exes, group_title_kws = _app_group_for(q)
    grouped = bool(group_exes or group_title_kws)
    browser_group = any(exe in _BROWSER_EXES for exe in group_exes)

    scored: List[Tuple[int, int, WindowInfo]] = []
    for idx, w in enumerate(windows):
        title_f = _fold_text(w.title)
        tier = 0
        if title_f in {q, q_stem} and q_stem:
            tier = 100
        else:
            stem = _window_process_stem(w.hwnd)
            stem_is_browser = stem in _BROWSER_EXES
            if grouped:
                if stem and stem in group_exes:
                    tier = 90
                elif any(_keyword_in_text(kw, title_f) for kw in group_title_kws):
                    # A web page title like "Settings - Google Chrome" is NOT the Settings app.
                    tier = 60 if (stem_is_browser and not browser_group) else 80
                elif _keyword_in_text(q, title_f) and not (stem_is_browser and not browser_group):
                    tier = 70
            else:
                if stem and q_stem and (
                    stem == q_stem
                    or (len(q_stem) >= 4 and (stem.startswith(q_stem) or q_stem.startswith(stem)))
                ):
                    tier = 90
                elif _keyword_in_text(q, title_f):
                    tier = 70
                elif len(q) >= 4 and q in title_f:
                    tier = 50
        if tier <= 0:
            continue
        bonus = 2 if not w.is_minimized else 0
        scored.append((tier + bonus, -idx, w))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [w for _, _, w in scored]


def _is_url_target(target: str) -> bool:
    t = (target or "").strip().strip('"')
    if not t or any(ch.isspace() for ch in t):
        return False
    low = t.lower()
    if low.startswith(("http://", "https://", "file://", "ftp://", "www.", "about:", "chrome://", "edge://")):
        return True
    if low.startswith("localhost"):
        return True
    if os.path.splitext(low)[1] in _EXECUTABLE_EXTS:
        return False
    if re.match(r"^[a-z0-9][a-z0-9-]*(\.[a-z0-9-]+)+(?::\d+)?(/.*)?$", low):
        host = low.split("/", 1)[0].split(":", 1)[0]
        return host.rsplit(".", 1)[-1] in _URL_TLDS
    return False


def _is_app_token(target: str) -> bool:
    """True for plain app names/executables ('OpenCode', 'chrome', 'notepad.exe') — not paths, URIs or documents."""
    t = (target or "").strip().strip('"')
    if not t or any(ch in t for ch in ("\n", "\r", "/", "\\")):
        return False
    low = t.lower()
    if re.match(r"^[a-z][a-z0-9+.-]*:", low):  # ms-settings:, mailto:, shell:, ...
        return False
    ext = os.path.splitext(low)[1]
    if ext and ext not in {".exe", ".com"}:
        return False
    return True


def _foreground_title() -> str:
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value or "(untitled)"
    except Exception:
        return "(unknown)"


def _get_foreground_hwnd() -> int:
    try:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _focus_window_hwnd(hwnd: int, title: str = "") -> Tuple[bool, str]:
    """Reliably bring hwnd to the foreground and verify it. Returns (ok, detail)."""
    if sys.platform != "win32":
        return True, "stub"
    try:
        import ctypes.wintypes as wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        cur_tid = int(kernel32.GetCurrentThreadId())
        hwnd = int(hwnd)
        if not user32.IsWindow(hwnd):
            return False, "the window no longer exists"
        if int(user32.GetForegroundWindow() or 0) == hwnd:
            return True, "already_foreground"

        for attempt in range(3):
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            elif attempt == 0:
                user32.ShowWindow(hwnd, SW_SHOW)
            fg = int(user32.GetForegroundWindow() or 0)
            fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            target_tid = int(user32.GetWindowThreadProcessId(hwnd, None))
            att_fg = False
            att_target = False
            try:
                if fg_tid and fg_tid != cur_tid:
                    att_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
                if target_tid and target_tid != cur_tid:
                    att_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))
                user32.keybd_event(VK_MENU, 0, 0, 0)
                user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
                user32.SetActiveWindow(hwnd)
                try:
                    user32.SetFocus(hwnd)
                except Exception:
                    pass
            finally:
                if att_target:
                    user32.AttachThreadInput(cur_tid, target_tid, False)
                if att_fg:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
            time.sleep(0.08)
            if int(user32.GetForegroundWindow() or 0) == hwnd:
                return True, "activated"

            # Fallback 1: SwitchToThisWindow (works across input queues)
            try:
                user32.SwitchToThisWindow(hwnd, True)
            except Exception:
                pass
            time.sleep(0.08)
            if int(user32.GetForegroundWindow() or 0) == hwnd:
                return True, "activated"

            # Fallback 2: classic minimize/restore trick (forces Windows to hand over foreground)
            if attempt == 0 and not user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_MINIMIZE)
                time.sleep(0.07)
                user32.ShowWindow(hwnd, SW_RESTORE)
                time.sleep(0.10)
                if int(user32.GetForegroundWindow() or 0) == hwnd:
                    return True, "restored and activated"

        return (
            False,
            f"Windows refused to bring '{title or 'the window'}' to the foreground "
            f"(foreground is still '{_foreground_title()}')",
        )
    except Exception as exc:
        return False, f"focus error: {exc}"


_BROWSER_BUBBLE_TITLES = ("restaurer les pages", "restore pages")


def _find_existing_browser_window(windows: Optional[List[WindowInfo]] = None) -> Optional[WindowInfo]:
    """Topmost non-minimized browser window (Chrome/Edge/Firefox/Brave/Opera/Vivaldi), if any."""
    if windows is None:
        windows = list_open_windows()
    fallback: Optional[WindowInfo] = None
    for w in windows:
        stem = _window_process_stem(w.hwnd)
        title_f = _fold_text(w.title)
        if any(b in title_f for b in _BROWSER_BUBBLE_TITLES):
            continue  # Chrome's own "Restore pages?" bubble is listed as a window; the browser is the one behind it
        is_browser = stem in _BROWSER_EXES or any(
            _keyword_in_text(kw, title_f) for kw in _BROWSER_TITLE_KEYWORDS
        )
        if not is_browser:
            continue
        if not w.is_minimized:
            return w
        if fallback is None:
            fallback = w
    return fallback


# --- Keyboard hold support (HTML5 games drop zero-duration taps) -------------------------------
_KEY_ALIASES = {
    "escape": "esc",
    "return": "enter",
    "control": "ctrl",
    "windows": "win",
    "super": "win",
    "meta": "win",
    "cmd": "win",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "page_up": "pageup",
    "page_down": "pagedown",
    "del": "delete",
    "ins": "insert",
    "spacebar": "space",
    " ": "space",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "bksp": "backspace",
    "back_space": "backspace",
    "caps": "capslock",
    "caps_lock": "capslock",
    "num_lock": "numlock",
    "scroll_lock": "scrolllock",
    "print_screen": "printscreen",
    "prtsc": "printscreen",
    "prtscr": "printscreen",
}
# Keys used to move/act in games: hold long enough for several animation frames to observe the press.
_HOLD_KEYS = {"w", "a", "s", "d", "space", "up", "down", "left", "right", "shift"}
_HOLD_SECONDS_MOVE = 0.42
_HOLD_SECONDS_CHAR = 0.30
_HOLD_SECONDS_KEY = 0.14
_HOLD_SECONDS_CHORD = 0.12


def _normalize_hotkey_keys(keys: List[str]) -> List[str]:
    out: List[str] = []
    for raw in keys or []:
        k = str(raw).strip().lower()
        if not k:
            continue
        out.append(_KEY_ALIASES.get(k, k))
    return out


def _hold_seconds_for_keys(keys: List[str]) -> float:
    if len(keys) > 1:
        return _HOLD_SECONDS_CHORD
    key = keys[0] if keys else ""
    if key in _HOLD_KEYS:
        return _HOLD_SECONDS_MOVE
    if len(key) == 1:
        return _HOLD_SECONDS_CHAR
    return _HOLD_SECONDS_KEY


def _send_single_key_with_hold(pyautogui_mod, key: str) -> Tuple[bool, float]:
    """Press and release one key with a real hold duration via pyautogui.keyDown/keyUp.

    Zero-duration taps (keyboard.send / pyautogui.press) deliver keydown and keyup almost
    simultaneously, so HTML5 canvas games (2048, Minecraft Classic, ...) that sample keyboard
    state per frame never see the key. Holding 0.14–0.42s registers reliably in both games
    and normal desktop apps. Returns (sent, hold_seconds); sent is False for unknown key names.
    """
    valid = set(getattr(pyautogui_mod, "KEYBOARD_KEYS", None) or [])
    if valid and key not in valid:
        return False, 0.0
    hold = _hold_seconds_for_keys([key])
    pressed = False
    try:
        pyautogui_mod.keyDown(key)
        pressed = True
        time.sleep(hold)
    finally:
        if pressed:
            try:
                pyautogui_mod.keyUp(key)
            except Exception:
                pass
    return True, hold


_UIA_TYPE_PRIORITY = {
    "Edit": 10.0,
    "Spinner": 10.0,
    "ComboBox": 9.5,
    "Button": 9.0,
    "Hyperlink": 8.5,
    "MenuItem": 8.5,
    "TabItem": 8.0,
    "CheckBox": 8.0,
    "RadioButton": 8.0,
    "ListItem": 7.0,
    "TreeItem": 6.5,
    "DataItem": 6.0,
}


_MODAL_CONTROL_NAMES = (
    "ne pas enregistrer",
    "don't save",
    "dont save",
    "discard changes",
    "remplacer le fichier",
    "replace the file",
    "enregistrer",
    "save",
    "annuler",
    "cancel",
    "oui",
    "yes",
    "non",
    "no",
    "ok",
    "nom du fichier",
    "file name",
    "fermer",
    "close",
)


def rank_uia_elements(elements: List[UIElement], max_elements: int = 90) -> List[UIElement]:
    """Rank collected UIA elements by interactivity, pinning modal/dialog controls FIRST so they are never truncated."""
    if len(elements) <= max_elements:
        for idx, el in enumerate(elements, 1):
            el.id = idx
        return elements

    def _score(el: UIElement) -> float:
        s = _UIA_TYPE_PRIORITY.get(el.control_type, 4.0)
        if el.is_enabled:
            s += 2.0
        name = (el.name or "").strip()
        name_low = name.lower()
        if name:
            s += 2.5 if len(name) <= 48 else 1.2
        # Always pin modal/dialog buttons and filename fields above the truncation cap!
        if el.control_type in {"Button", "Edit", "ComboBox"} and el.bbox.top >= 70:
            if any(m == name_low or m in name_low for m in _MODAL_CONTROL_NAMES):
                s += 100.0
        w = max(1, el.bbox.right - el.bbox.left)
        h = max(1, el.bbox.bottom - el.bbox.top)
        area = w * h
        # Penalize huge background containers or tiny 6px specks
        if area > 450_000:
            s -= 3.5
        elif 200 <= area <= 120_000:
            s += 1.0
        # Mild preference for upper/main interactive chrome (ribbons, toolbars, primary content)
        s -= min(el.bbox.top, 2000) * 0.0005
        return s

    ranked = sorted(elements, key=_score, reverse=True)[:max_elements]
    # Preserve natural top-to-bottom, left-to-right reading order for the LLM
    ranked.sort(key=lambda e: (e.bbox.top // 24, e.bbox.left))
    for idx, el in enumerate(ranked, 1):
        el.id = idx
    return ranked


class _NativeUIAWorker:
    """Single-STA-thread native C++ IUIAutomation FindAll + ElementFromPoint worker (deep, fast, deadlock-free)."""

    def __init__(self, max_elements: int = 120) -> None:
        self.max_elements = max_elements
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="win_uia_native",
        )
        self._initialized = False
        self._uia = None
        self._uia_mod = None
        self._interactive_cond = None
        self._text_cond = None
        self._cache_req = None

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _ensure_init(self) -> None:
        if self._initialized or sys.platform != "win32":
            return
        sys.coinit_flags = 2  # STA COM
        import comtypes  # type: ignore
        import comtypes.client  # type: ignore

        try:
            comtypes.CoInitialize()
        except Exception:
            pass

        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            "{ff48dba4-60ef-4201-aa87-54103eef594e}",
            interface=uia_mod.IUIAutomation,
        )

        # Build a single C++ OR condition matching all interactive control types
        conds = [
            uia.CreatePropertyCondition(UIA_ControlTypePropertyId, cid)
            for cid in UIA_CONTROL_TYPE_MAP.keys()
        ]
        cond = conds[0]
        for nxt in conds[1:]:
            cond = uia.CreateOrCondition(cond, nxt)

        # Cache all needed properties in one cross-process COM call per element
        cache_req = uia.CreateCacheRequest()
        for prop_id in (
            UIA_NamePropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsEnabledPropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_AutomationIdPropertyId,
            UIA_IsPasswordPropertyId,
            UIA_SelectionItemIsSelectedPropertyId,
            UIA_ToggleToggleStatePropertyId,
            UIA_ValueValuePropertyId,
            UIA_IsSelectionItemPatternAvailablePropertyId,
            UIA_IsTogglePatternAvailablePropertyId,
        ):
            cache_req.AddProperty(prop_id)

        self._uia_mod = uia_mod
        self._uia = uia
        self._interactive_cond = cond
        self._text_cond = uia.CreatePropertyCondition(UIA_ControlTypePropertyId, 50020)  # Text
        self._cache_req = cache_req
        self._initialized = True

    def extract(
        self,
        mon_left: int,
        mon_top: int,
        mon_width: int,
        mon_height: int,
        cursor_px: Optional[Tuple[int, int]],
        timeout_sec: float = 0.70,
    ) -> Tuple[str, str, str, List[UIElement]]:
        if sys.platform != "win32":
            return "Non-Windows Stub", "stub.exe", "", []
        fut = self._executor.submit(
            self._extract_on_sta,
            mon_left,
            mon_top,
            mon_width,
            mon_height,
            cursor_px,
        )
        try:
            return fut.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError:
            logger.debug("Native UIA FindAll timed out (>%.2fs); continuing with frame.", timeout_sec)
            return self._fallback_foreground_title(), "unknown", "", []
        except Exception as exc:
            logger.debug("Native UIA extraction skipped (%s).", exc)
            return self._fallback_foreground_title(), "unknown", "", []

    def invoke_background(self, x_px: int, y_px: int, text_value: Optional[str] = None, timeout_sec: float = 0.35) -> Tuple[bool, str]:
        """Background Mode: invoke UIA InvokePattern (click) or ValuePattern (type) WITHOUT moving the user's mouse."""
        if sys.platform != "win32":
            return True, "[Stub] Background UIA invoked."
        fut = self._executor.submit(self._invoke_bg_on_sta, int(x_px), int(y_px), text_value)
        try:
            return fut.result(timeout=timeout_sec)
        except Exception as exc:
            return False, f"Background UIA invoke timed out/failed: {exc}"

    def _invoke_bg_on_sta(self, x_px: int, y_px: int, text_value: Optional[str]) -> Tuple[bool, str]:
        self._ensure_init()
        import ctypes.wintypes as wintypes

        pt = wintypes.POINT(x_px, y_px)
        el = self._uia.ElementFromPoint(pt)
        if el is None:
            return False, "No UIA element at target for Background Mode."
        name = (el.CurrentName or "").strip() or "control"
        if text_value is not None:
            try:
                vp = el.GetCurrentPattern(UIA_ValuePatternId)
                if vp is not None:
                    vp.QueryInterface(self._uia_mod.IUIAutomationValuePattern).SetValue(text_value)
                    return True, f"Background UIA set value on '{name}' without moving mouse."
            except Exception as exc:
                return False, f"Control '{name}' does not support background ValuePattern ({exc})."
        try:
            ip = el.GetCurrentPattern(UIA_InvokePatternId)
            if ip is not None:
                ip.QueryInterface(self._uia_mod.IUIAutomationInvokePattern).Invoke()
                return True, f"Background UIA invoked '{name}' without moving mouse."
        except Exception:
            pass
        # UFO-style fallback patterns: Toggle (checkbox/switch), SelectionItem (tab/list/radio), ExpandCollapse (dropdown/tree)
        for pid, iface_name, method_name, verb in (
            (UIA_TogglePatternId, "IUIAutomationTogglePattern", "Toggle", "toggled"),
            (UIA_SelectionItemPatternId, "IUIAutomationSelectionItemPattern", "Select", "selected"),
            (UIA_ExpandCollapsePatternId, "IUIAutomationExpandCollapsePattern", "Expand", "expanded"),
        ):
            try:
                pat = el.GetCurrentPattern(pid)
                if pat is not None:
                    getattr(pat.QueryInterface(getattr(self._uia_mod, iface_name)), method_name)()
                    return True, f"Background UIA {verb} '{name}' via {iface_name}."
            except Exception:
                continue
        return False, f"Control '{name}' does not expose UIA Invoke/Toggle/Select/Expand pattern; switch to DRIVE mode or use Chrome Extension DOM."

    def invoke_pattern(
        self,
        x_px: int,
        y_px: int,
        pattern: str = "auto",
        value: Optional[str] = None,
        timeout_sec: float = 0.40,
    ) -> Tuple[bool, str]:
        """UFO-style explicit UIA Control Pattern dispatcher (invoke, set_value, toggle, select, expand, collapse, scroll_down, scroll_up, auto)."""
        if sys.platform != "win32":
            return True, f"[Stub] UIA pattern '{pattern}' invoked."
        fut = self._executor.submit(self._invoke_pattern_on_sta, int(x_px), int(y_px), (pattern or "auto").strip().lower(), value)
        try:
            return fut.result(timeout=timeout_sec)
        except Exception as exc:
            return False, f"UIA pattern '{pattern}' timed out/failed: {exc}"

    def _invoke_pattern_on_sta(
        self,
        x_px: int,
        y_px: int,
        pattern: str,
        value: Optional[str],
    ) -> Tuple[bool, str]:
        self._ensure_init()
        import ctypes.wintypes as wintypes

        el = self._uia.ElementFromPoint(wintypes.POINT(x_px, y_px))
        if el is None:
            return False, f"No UIA element at ({x_px},{y_px})."
        name = (el.CurrentName or "").strip() or "control"
        if pattern == "auto":
            return self._invoke_bg_on_sta(x_px, y_px, value)
        if pattern == "set_value":
            if value is None:
                return False, "set_value requires text."
            vp = el.GetCurrentPattern(UIA_ValuePatternId)
            if vp is None:
                return False, f"'{name}' does not support ValuePattern."
            vp.QueryInterface(self._uia_mod.IUIAutomationValuePattern).SetValue(value)
            return True, f"UIA ValuePattern.SetValue on '{name}' ({len(value)} chars)."
        if pattern == "invoke":
            ip = el.GetCurrentPattern(UIA_InvokePatternId)
            if ip is None:
                return False, f"'{name}' does not support InvokePattern."
            ip.QueryInterface(self._uia_mod.IUIAutomationInvokePattern).Invoke()
            return True, f"UIA InvokePattern.Invoke on '{name}'."
        if pattern == "toggle":
            tp = el.GetCurrentPattern(UIA_TogglePatternId)
            if tp is None:
                return False, f"'{name}' does not support TogglePattern."
            tp.QueryInterface(self._uia_mod.IUIAutomationTogglePattern).Toggle()
            return True, f"UIA TogglePattern.Toggle on '{name}'."
        if pattern == "select":
            sp = el.GetCurrentPattern(UIA_SelectionItemPatternId)
            if sp is None:
                return False, f"'{name}' does not support SelectionItemPattern."
            sp.QueryInterface(self._uia_mod.IUIAutomationSelectionItemPattern).Select()
            return True, f"UIA SelectionItemPattern.Select on '{name}'."
        if pattern in {"expand", "collapse"}:
            ep = el.GetCurrentPattern(UIA_ExpandCollapsePatternId)
            if ep is None:
                return False, f"'{name}' does not support ExpandCollapsePattern."
            iface = ep.QueryInterface(self._uia_mod.IUIAutomationExpandCollapsePattern)
            iface.Expand() if pattern == "expand" else iface.Collapse()
            return True, f"UIA ExpandCollapsePattern.{pattern.title()} on '{name}'."
        if pattern in {"scroll_down", "scroll_up"}:
            scp = el.GetCurrentPattern(UIA_ScrollPatternId)
            if scp is None:
                return False, f"'{name}' does not support ScrollPattern."
            iface = scp.QueryInterface(self._uia_mod.IUIAutomationScrollPattern)
            # ScrollAmount: NoAmount=2, LargeIncrement=1, LargeDecrement=0
            vert = 1 if pattern == "scroll_down" else 0
            iface.Scroll(2, vert)
            return True, f"UIA ScrollPattern.{pattern} on '{name}'."
        return False, f"Unknown UIA pattern '{pattern}'."

    def inspect_point(self, x_px: int, y_px: int, timeout_sec: float = 0.18) -> Tuple[str, str]:
        """Fast (<5ms) STA lookup of foreground window title and UIA control directly under (x_px, y_px)."""
        if sys.platform != "win32":
            return "Non-Windows Stub", ""
        fut = self._executor.submit(self._inspect_point_on_sta, int(x_px), int(y_px))
        try:
            return fut.result(timeout=timeout_sec)
        except Exception:
            return self._fallback_foreground_title(), ""

    def _inspect_point_on_sta(self, x_px: int, y_px: int) -> Tuple[str, str]:
        self._ensure_init()
        import ctypes.wintypes as wintypes

        win_title = self._fallback_foreground_title()
        label = ""
        try:
            pt = wintypes.POINT(x_px, y_px)
            hit = self._uia.ElementFromPoint(pt)
            if hit is not None:
                cname = (hit.CurrentName or "").strip()
                ctype = UIA_CONTROL_TYPE_MAP.get(hit.CurrentControlType, "")
                if cname:
                    label = f"{ctype}: {cname}" if ctype else cname
        except Exception:
            pass
        return win_title, label

    @staticmethod
    def _selected_state(prop: Callable[[int], Any]) -> Optional[bool]:
        """Ticked / selected state, or None for controls that have none.

        A control without a pattern still answers False for its state, so ask first whether the pattern exists.
        Without that, every ticked checkbox looked unticked.
        """
        if prop(UIA_IsTogglePatternAvailablePropertyId):
            return {0: False, 1: True}.get(prop(UIA_ToggleToggleStatePropertyId))
        if prop(UIA_IsSelectionItemPatternAvailablePropertyId):
            return bool(prop(UIA_SelectionItemIsSelectedPropertyId))
        return None

    def browser_tabs(self, timeout_sec: float = 0.6) -> Optional[Tuple[int, Tuple[int, ...], Dict[Tuple[int, ...], str]]]:
        """(window, selected tab id, {tab id: title}) of the foreground Chromium browser, or None for other windows."""
        if sys.platform != "win32":
            return None
        try:
            return self._executor.submit(self._browser_tabs_on_sta).result(timeout=timeout_sec)
        except Exception:
            return None

    def _native_tabs(self, hwnd: int) -> List[Any]:
        self._ensure_init()
        root = self._uia.ElementFromHandle(hwnd)
        arr = root.FindAll(TreeScope_Descendants, self._uia.CreatePropertyCondition(UIA_ControlTypePropertyId, 50019))
        # Web pages can contain "tabs" of their own; the browser's real ones have these classes.
        els = [arr.GetElement(i) for i in range(arr.Length)]
        return [e for e in els if e.CurrentClassName in ("Tab", "TabView", "EdgeTab")]

    def _browser_tabs_on_sta(self):
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        cls = ctypes.create_unicode_buffer(64)
        ctypes.windll.user32.GetClassNameW(hwnd, cls, 64)
        if not cls.value.startswith("Chrome_WidgetWin"):
            return None
        selected = None
        tabs: Dict[Tuple[int, ...], str] = {}
        for el in self._native_tabs(hwnd):
            key = tuple(el.GetRuntimeId())
            tabs[key] = (el.CurrentName or "").strip()
            if el.GetCurrentPropertyValue(UIA_SelectionItemIsSelectedPropertyId):
                selected = key
        return (int(hwnd), selected, tabs) if selected is not None else None

    def select_browser_tab(self, tab_id: Tuple[int, ...], timeout_sec: float = 0.8) -> bool:
        """Switch to a tab without the mouse."""
        if sys.platform != "win32":
            return False

        def run() -> bool:
            for el in self._native_tabs(ctypes.windll.user32.GetForegroundWindow()):
                if tuple(el.GetRuntimeId()) == tuple(tab_id):
                    pat = el.GetCurrentPattern(UIA_SelectionItemPatternId)
                    pat.QueryInterface(self._uia_mod.IUIAutomationSelectionItemPattern).Select()
                    return True
            return False

        try:
            return bool(self._executor.submit(run).result(timeout=timeout_sec))
        except Exception:
            return False

    def focused_field(self, timeout_sec: float = 0.25) -> Optional[dict]:
        """Type, height and text of the single-line field that has keyboard focus. None if there is none, or it is a password."""
        if sys.platform != "win32":
            return None
        try:
            return self._executor.submit(self._focused_field_on_sta).result(timeout=timeout_sec)
        except Exception:
            return None

    def _focused_field_on_sta(self) -> Optional[dict]:
        self._ensure_init()
        el = self._uia.GetFocusedElement()
        ctype = UIA_CONTROL_TYPE_MAP.get(el.CurrentControlType, "") if el is not None else ""
        if ctype not in {"Edit", "Spinner"} or el.CurrentIsPassword:
            return None
        rect = el.CurrentBoundingRectangle
        if int(rect.bottom) - int(rect.top) > 60:  # a multi-line editor, not a form box
            return None
        value = str(el.GetCurrentPropertyValue(UIA_ValueValuePropertyId) or "")
        if "\n" in value or len(value) > 200:
            return None
        return {"type": ctype, "name": (el.CurrentName or "").strip(), "value": value}

    @staticmethod
    def _fallback_foreground_title() -> str:
        try:
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            if not hwnd:
                return "Desktop"
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            return buf.value or "Desktop"
        except Exception:
            return "Unknown Window"

    def _extract_on_sta(
        self,
        mon_left: int,
        mon_top: int,
        mon_width: int,
        mon_height: int,
        cursor_px: Optional[Tuple[int, int]],
    ) -> Tuple[str, str, str, List[UIElement]]:
        self._ensure_init()
        import ctypes.wintypes as wintypes

        # 1. Identify exact OS element directly under the mouse cursor (<2ms)
        cursor_label = ""
        if cursor_px is not None:
            try:
                pt = wintypes.POINT(int(cursor_px[0]), int(cursor_px[1]))
                hit = self._uia.ElementFromPoint(pt)
                if hit is not None:
                    cname = (hit.CurrentName or "").strip()
                    ctype = UIA_CONTROL_TYPE_MAP.get(hit.CurrentControlType, "")
                    if cname:
                        cursor_label = f"{ctype}: {cname}" if ctype else cname
            except Exception:
                pass

        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return "Desktop", "explorer.exe", cursor_label, []

        pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        process_name = f"pid:{pid.value}"
        window_title = self._fallback_foreground_title()

        root_el = self._uia.ElementFromHandle(hwnd)
        if root_el is None:
            return window_title, process_name, cursor_label, []

        # 2. Deep C++ FindAllBuildCache across ALL depths (Paint ribbon, Chrome web buttons, Explorer, etc.)
        arr = root_el.FindAllBuildCache(TreeScope_Descendants, self._interactive_cond, self._cache_req)
        if arr is None:
            return window_title, process_name, cursor_label, []

        mon_right = mon_left + mon_width
        mon_bottom = mon_top + mon_height
        elements: List[UIElement] = []
        seen_boxes: set[Tuple[int, int, int, int]] = set()
        total = min(arr.Length, 1000)
        collect_limit = max(self.max_elements * 4, 360)

        for i in range(total):
            if len(elements) >= collect_limit:
                break
            try:
                el = arr.GetElement(i)
                if el.CachedIsOffscreen:
                    continue
                rect = el.CachedBoundingRectangle
                left = max(mon_left, int(rect.left))
                top = max(mon_top, int(rect.top))
                right = min(mon_right, int(rect.right))
                bottom = min(mon_bottom, int(rect.bottom))
                if right - left < 6 or bottom - top < 6:
                    continue

                name = (el.CachedName or "").strip()
                auto_id = (el.CachedAutomationId or "").strip()
                if not name and not auto_id:
                    continue

                box_key = (left // 4, top // 4, right // 4, bottom // 4)
                if box_key in seen_boxes:
                    continue
                seen_boxes.add(box_key)

                ctype = UIA_CONTROL_TYPE_MAP.get(el.CachedControlType, "Control")
                is_pwd = False
                try:
                    is_pwd = bool(el.CachedIsPassword)
                except Exception:
                    is_pwd = False
                try:
                    is_selected = self._selected_state(el.GetCachedPropertyValue)
                except Exception:
                    is_selected = None
                value = ""
                # Short single-line fields only: never whole documents, never passwords.
                if not is_pwd and ctype in {"Edit", "Spinner", "ComboBox"} and bottom - top <= 60:
                    try:
                        value = str(el.GetCachedPropertyValue(UIA_ValueValuePropertyId) or "")
                    except Exception:
                        value = ""
                    if len(value) > 80 or "\n" in value:
                        value = ""
                elements.append(
                    UIElement(
                        id=len(elements) + 1,
                        name=("[PASSWORD FIELD - REDACTED]" if is_pwd else name),
                        control_type=ctype,
                        automation_id=auto_id,
                        bbox=BoundingBox(left=left, top=top, right=right, bottom=bottom),
                        is_enabled=bool(el.CachedIsEnabled),
                        is_selected=is_selected,
                        value=value,
                    )
                )
            except Exception:
                continue

        elements = rank_uia_elements(elements, max_elements=self.max_elements)
        return window_title, process_name, cursor_label, elements

    def page_texts(self, hwnd: int, mon_left: int, mon_top: int, mon_width: int, mon_height: int,
                   timeout_sec: float = 0.40) -> List[Tuple[str, int, int, int, int]]:
        """Visible text of one window, read separately so a slow page never costs the control list."""
        if sys.platform != "win32" or not hwnd:
            return []

        def run() -> List[Tuple[str, int, int, int, int]]:
            self._ensure_init()
            root = self._uia.ElementFromHandle(hwnd)
            return [] if root is None else self._page_texts(root, mon_left, mon_top, mon_left + mon_width, mon_top + mon_height)

        try:
            return self._executor.submit(run).result(timeout=timeout_sec)
        except Exception as exc:
            logger.debug("Page text skipped (%s).", type(exc).__name__)
            return []

    def _page_texts(self, root_el: Any, left: int, top: int, right: int, bottom: int) -> List[Tuple[str, int, int, int, int]]:
        """Visible text of the window (not offered as targets). Lets the gate see instructions a page aims at AI agents."""
        out: List[Tuple[str, int, int, int, int]] = []
        try:
            arr = root_el.FindAllBuildCache(TreeScope_Descendants, self._text_cond, self._cache_req)
            for i in range(min(arr.Length if arr is not None else 0, 400)):
                el = arr.GetElement(i)
                if el.CachedIsOffscreen:
                    continue
                name = " ".join((el.CachedName or "").split())
                r = el.CachedBoundingRectangle
                box = (max(left, int(r.left)), max(top, int(r.top)), min(right, int(r.right)), min(bottom, int(r.bottom)))
                if 2 <= len(name) <= 500 and box[2] > box[0] and box[3] > box[1]:
                    out.append((name,) + box)
                if len(out) >= 200:
                    break
        except Exception:
            return []
        return out


class WindowsBridge:
    """Thread-safe full-PC Windows capture, deep UIA FindAll, 4x cursor zoom, and Win32 executor."""

    def __init__(
        self,
        monitor_index: int = 1,
        max_frame_width: int = 1280,
        jpeg_quality: int = 75,
        max_elements: int = 120,
        dry_run: bool = False,
        browser_dom: Optional[BrowserDOMClient] = None,
        screen_hud: Optional[object] = None,
        human_guard: Optional[object] = None,
        mouse_speed: str = "normal",
        execution_mode: str = "drive",
        private_app: str = "",
        exclude_apps: str = "",
        input_sender: Optional[WinInputSender] = None,
    ) -> None:
        enable_windows_dpi_awareness()
        self.monitor_index = monitor_index
        self.max_frame_width = max_frame_width
        self.jpeg_quality = jpeg_quality
        self.max_elements = max_elements
        self.dry_run = dry_run
        self._last_thumb: Optional[np.ndarray] = None
        self._last_gray_full: Optional[np.ndarray] = None
        self._pre_action_gray_full: Optional[np.ndarray] = None
        self._last_action_xy_px: Optional[Tuple[int, int]] = None
        self._last_roi_radius_px: int = 48
        self.last_capture_timings: Dict[str, float] = {
            "capture_ms": 0.0,
            "uia_ms": 0.0,
            "dom_ms": 0.0,
            "render_ms": 0.0,
            "total_ms": 0.0,
        }
        self._last_real_window_title: str = ""
        self._last_real_window_hwnd: int = 0
        self._last_real_window_identity: Optional[Tuple[int, int, float]] = None
        # What the watching feed saw last (capture_snapshot(passive=True)). It is kept apart from the fields above,
        # which belong to whoever is acting: they answer "what changed since the picture I decided on?".
        self._feed_thumb: Optional[np.ndarray] = None
        self._feed_state: Optional[Tuple[float, np.ndarray, np.ndarray, str, int, Optional[Tuple[int, int, float]]]] = None
        self._last_app_hwnd: int = 0  # the last window that was not one of the agent's own, seen by any capture
        self._capture_lock = threading.Lock()
        self._uia_worker = _NativeUIAWorker(max_elements=max_elements)
        self.browser_dom = browser_dom
        self.screen_hud = screen_hud
        self.human_guard = human_guard
        self.mouse_speed = mouse_speed
        self.execution_mode = "dry_run" if dry_run else (execution_mode or "drive")
        self.private_app = (private_app or "").strip()
        self.exclude_apps = [a.strip().lower() for a in (exclude_apps or "").split(",") if a.strip()]
        # Tagged, held-key-tracking low-level input sender (Freefall-style dwExtraInfo tagging).
        self._input_sender = input_sender or default_sender

        import mss  # type: ignore
        import pyautogui  # type: ignore

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.03
        self._mss_mod = mss
        self._pyautogui = pyautogui

    def close(self) -> None:
        self._uia_worker.close()
        if self.browser_dom is not None:
            self.browser_dom.close()

    def _mouse_duration(self) -> float:
        return {"slow": 0.28, "normal": 0.09, "fast": 0.015}.get(self.mouse_speed, 0.09)

    def list_monitors(self) -> List[Dict[str, int]]:
        """List all connected physical displays (1-indexed for mss)."""
        if self._mss_mod is None:
            return [{"index": 1, "left": 0, "top": 0, "width": 1920, "height": 1080}]
        try:
            with self._mss_mod.mss() as sct:
                out = []
                for idx, m in enumerate(sct.monitors[1:], 1):
                    out.append({
                        "index": idx,
                        "left": int(m["left"]),
                        "top": int(m["top"]),
                        "width": int(m["width"]),
                        "height": int(m["height"]),
                    })
                return out
        except Exception:
            return [{"index": self.monitor_index, "left": 0, "top": 0, "width": 1920, "height": 1080}]

    def switch_monitor(self, monitor_index: int) -> Tuple[bool, str]:
        """Switch active capture & control display on multi-monitor setups."""
        mons = self.list_monitors()
        valid = {m["index"] for m in mons}
        if monitor_index not in valid:
            return False, f"Monitor {monitor_index} not found. Available: {sorted(valid)}"
        self.monitor_index = int(monitor_index)
        self._last_thumb = None
        m = next(x for x in mons if x["index"] == monitor_index)
        return True, f"Switched to monitor {monitor_index} ({m['width']}x{m['height']} at {m['left']},{m['top']})."

    def get_foreground_window_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """Return (left, top, right, bottom) of the active foreground window for window-relative coordinates."""
        if not IS_WINDOWS:
            return None
        try:
            import ctypes.wintypes as wintypes
            hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if not hwnd:
                return None
            rect = wintypes.RECT()
            if ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                if rect.right > rect.left and rect.bottom > rect.top:
                    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        except Exception:
            pass
        return None

    def execute_modifier_scroll(
        self,
        delta: int,
        modifiers: List[str],
        x_px: Optional[int] = None,
        y_px: Optional[int] = None,
        snapshot: Optional[ScreenSnapshot] = None,
    ) -> Tuple[bool, str]:
        """Scroll while holding optional modifiers (e.g. Ctrl+Scroll zoom, Shift+Scroll horizontal pan)."""
        mods = [str(m).strip().lower() for m in (modifiers or []) if str(m).strip()]
        if self.dry_run or self.execution_mode == "dry_run":
            return True, f"[DRY-RUN] Would scroll {delta} with modifiers={mods}"
        if not IS_WINDOWS or default_sender is None:
            return True, f"[Stub] Modifier scroll {delta} with {mods}"
        if snapshot is not None:
            fg_ok, fg_msg = self._ensure_input_target_foreground(snapshot)
            if not fg_ok:
                return False, fg_msg
        if self.human_guard is not None:
            self.human_guard.suppress_for(0.45)
        try:
            default_sender.modifier_guard()
            for m in mods:
                default_sender.press_key(m)
            if mods:
                time.sleep(0.03)
            default_sender.scroll_mouse(int(delta), x_px, y_px)
            if mods:
                time.sleep(0.03)
            for m in reversed(mods):
                default_sender.release_key(m)
            return True, f"Scrolled {delta} with modifiers={mods}."
        except Exception as exc:
            try:
                default_sender.release_all()
            except Exception:
                pass
            return False, f"Modifier scroll error: {exc}"

    def execute_bezier_drag(
        self,
        points_px: List[Tuple[int, int]],
        duration_ms: int = 420,
        button: str = "left",
        modifiers: Optional[List[str]] = None,
        snapshot: Optional[ScreenSnapshot] = None,
    ) -> Tuple[bool, str]:
        """Execute a smooth Bezier curved drag (supports left/right/middle button & Shift/Ctrl/Alt chords)."""
        if len(points_px) < 2:
            return False, "Bezier drag requires at least 2 points."
        mods = [str(m).strip().lower() for m in (modifiers or []) if str(m).strip()]
        btn = button if button in {"left", "right", "middle"} else "left"
        if self.dry_run or self.execution_mode == "dry_run":
            return True, f"[DRY-RUN] Bezier {btn}-drag through {len(points_px)} points (mods={mods})"
        if not IS_WINDOWS or default_sender is None:
            return True, f"[Stub] Bezier {btn}-drag through {len(points_px)} points"
        if snapshot is not None:
            fg_ok, fg_msg = self._ensure_input_target_foreground(snapshot)
            if not fg_ok:
                return False, fg_msg
        if self.human_guard is not None:
            self.human_guard.suppress_for(max(0.6, duration_ms / 1000.0 + 0.35))
        try:
            from motor_controller import interpolate_bezier_path
            from win_input import (
                clear_the_way,
                MOUSEEVENTF_ABSOLUTE,
                MOUSEEVENTF_LEFTDOWN,
                MOUSEEVENTF_LEFTUP,
                MOUSEEVENTF_MOVE,
                MOUSEEVENTF_RIGHTDOWN,
                MOUSEEVENTF_RIGHTUP,
                MOUSEEVENTF_VIRTUALDESK,
                _mouse_record,
                _send_records,
            )
            path = interpolate_bezier_path(points_px, steps=max(12, min(48, int(duration_ms / 14))))
            down_f = MOUSEEVENTF_LEFTDOWN if btn == "left" else (0x0020 if btn == "middle" else MOUSEEVENTF_RIGHTDOWN)
            up_f = MOUSEEVENTF_LEFTUP if btn == "left" else (0x0040 if btn == "middle" else MOUSEEVENTF_RIGHTUP)
            default_sender.modifier_guard()
            for m in mods:
                default_sender.press_key(m)
            sx, sy = path[0]
            clear_the_way(sx, sy)
            default_sender.move_mouse(sx, sy)
            time.sleep(0.04)
            ax, ay = default_sender._to_abs(sx, sy)
            _send_records([_mouse_record(ax, ay, 0, down_f | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])
            step_sleep = max(0.008, (duration_ms / 1000.0) / len(path))
            for px, py in path[1:]:
                ax, ay = default_sender._to_abs(px, py)
                _send_records([_mouse_record(ax, ay, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])
                time.sleep(step_sleep)
            ex, ey = path[-1]
            ax, ay = default_sender._to_abs(ex, ey)
            _send_records([_mouse_record(ax, ay, 0, up_f | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)])
            for m in reversed(mods):
                default_sender.release_key(m)
            return True, f"Bezier {btn}-dragged {len(points_px)} control points ({path[0]} -> {path[-1]}, mods={mods})."
        except Exception as exc:
            try:
                default_sender.release_all()
            except Exception:
                pass
            return False, f"Bezier drag error: {exc}"

    def get_monitor_rect(self) -> dict:
        with self._mss_mod.mss() as sct:
            monitors = sct.monitors
            idx = self.monitor_index if self.monitor_index < len(monitors) else 1
            return dict(monitors[idx])

    def browser_tabs(self):
        return self._uia_worker.browser_tabs()

    def focused_field(self) -> Optional[dict]:
        """The single-line text box that has keyboard focus (type, name, value), or None."""
        return self._uia_worker.focused_field()

    def select_browser_tab(self, tab_id: Tuple[int, ...]) -> bool:
        return self._uia_worker.select_browser_tab(tab_id)

    def inspect_point_label(self, x_px: int, y_px: int) -> Tuple[str, str]:
        return self._uia_worker.inspect_point(x_px, y_px)

    def capture_keyframe_jpeg(
        self,
        max_width: int = 960,
        quality: int = 68,
        marker_norm: Optional[Tuple[int, int]] = None,
    ) -> Tuple[bytes, int, int]:
        """Capture a lightweight JPEG keyframe for workflow recording with an optional orange click ring."""
        with self._capture_lock:
            with self._mss_mod.mss() as sct:
                monitors = sct.monitors
                idx = self.monitor_index if self.monitor_index < len(monitors) else 1
                mon = monitors[idx]
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.rgb)

        w, h = img.size
        if w > max_width:
            scale = max_width / float(w)
            img = img.resize((max_width, max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
            w, h = img.size

        if marker_norm is not None:
            draw = ImageDraw.Draw(img)
            mx = int(round(marker_norm[0] / 1000.0 * w))
            my = int(round(marker_norm[1] / 1000.0 * h))
            r = 16
            draw.ellipse((mx - r, my - r, mx + r, my + r), outline=(255, 102, 0), width=3)
            draw.ellipse((mx - 3, my - 3, mx + 3, my + 3), fill=(255, 102, 0))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), w, h

    def _get_cursor(self, mon: dict) -> Tuple[Optional[Tuple[int, int]], Optional[int], Optional[int]]:
        try:
            px, py = self._pyautogui.position()
            rx = int(round((px - mon["left"]) / max(1, mon["width"]) * 1000.0))
            ry = int(round((py - mon["top"]) / max(1, mon["height"]) * 1000.0))
            if 0 <= rx <= 1000 and 0 <= ry <= 1000:
                return (int(px), int(py)), rx, ry
        except Exception:
            pass
        return None, None, None

    def capture_cursor_zoom_jpeg(self, crop_px: int = 200, zoom_out_px: int = 512) -> Tuple[bytes, str]:
        """Capture an unobstructed 2.5x-4x magnified crop around the live cursor + exact ElementFromPoint name."""
        with self._capture_lock:
            with self._mss_mod.mss() as sct:
                monitors = sct.monitors
                idx = self.monitor_index if self.monitor_index < len(monitors) else 1
                mon = monitors[idx]
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.rgb)

            cursor_px, _, _ = self._get_cursor(mon)
            if cursor_px is None:
                return b"", ""
            _, _, cursor_label, _ = self._uia_worker.extract(
                mon["left"], mon["top"], mon["width"], mon["height"], cursor_px, timeout_sec=0.35
            )
            lx = cursor_px[0] - mon["left"]
            ly = cursor_px[1] - mon["top"]
            half = crop_px // 2
            x1 = max(0, lx - half)
            y1 = max(0, ly - half)
            x2 = min(img.width, x1 + crop_px)
            y2 = min(img.height, y1 + crop_px)
            cropped = img.crop((x1, y1, x2, y2)).resize((zoom_out_px, zoom_out_px), Image.Resampling.NEAREST)

            # Draw a thin hollow ring around the exact cursor point without covering the icon
            draw = ImageDraw.Draw(cropped)
            sx = int((lx - x1) / max(1, x2 - x1) * zoom_out_px)
            sy = int((ly - y1) / max(1, y2 - y1) * zoom_out_px)
            draw.ellipse([sx - 24, sy - 24, sx + 24, sy + 24], outline=(0, 255, 110), width=2)

            buf = io.BytesIO()
            cropped.save(buf, format="JPEG", quality=88)
            return buf.getvalue(), cursor_label

    def capture_region_zoom_jpeg(
        self,
        center_x_norm: int,
        center_y_norm: int,
        crop_px: int = 340,
        out_px: int = 640,
    ) -> Tuple[bytes, Tuple[int, int, int, int]]:
        """Capture a native-resolution crop around (center_x_norm, center_y_norm) with local 0..1000 ticks.
        Returns (jpeg_bytes, (x1_px, y1_px, x2_px, y2_px)) in monitor-local pixel coordinates.
        """
        with self._capture_lock:
            with self._mss_mod.mss() as sct:
                monitors = sct.monitors
                idx = self.monitor_index if self.monitor_index < len(monitors) else 1
                mon = monitors[idx]
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.rgb)

        w, h = img.size
        cx = int(round(max(0, min(1000, center_x_norm)) / 1000.0 * max(1, w - 1)))
        cy = int(round(max(0, min(1000, center_y_norm)) / 1000.0 * max(1, h - 1)))
        crop_px = max(120, int(crop_px))
        half = crop_px // 2
        x1 = max(0, min(w - crop_px, cx - half)) if w >= crop_px else 0
        y1 = max(0, min(h - crop_px, cy - half)) if h >= crop_px else 0
        x2 = min(w, x1 + crop_px)
        y2 = min(h, y1 + crop_px)

        cropped = img.crop((x1, y1, x2, y2)).resize((out_px, out_px), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(cropped)
        font = ImageFont.load_default()
        # Labeled cyan edge ticks every 100 local-normalized units on ALL FOUR edges (0..1000)
        for tick in range(100, 1000, 100):
            pos = int(round(tick / 1000.0 * (out_px - 1)))
            draw.line((pos, 0, pos, 10), fill=(0, 220, 255), width=1)
            draw.line((pos, out_px - 11, pos, out_px - 1), fill=(0, 220, 255), width=1)
            draw.line((0, pos, 10, pos), fill=(0, 220, 255), width=1)
            draw.line((out_px - 11, pos, out_px - 1, pos), fill=(0, 220, 255), width=1)
            if tick % 200 == 0:
                lbl = str(tick)
                draw.rectangle((pos - 10, 11, pos + 12, 22), fill=(0, 0, 0))
                draw.text((pos - 9, 11), lbl, fill=(0, 235, 255), font=font)
                draw.rectangle((pos - 10, out_px - 24, pos + 12, out_px - 13), fill=(0, 0, 0))
                draw.text((pos - 9, out_px - 24), lbl, fill=(0, 235, 255), font=font)
                draw.rectangle((12, pos - 6, 34, pos + 6), fill=(0, 0, 0))
                draw.text((13, pos - 6), lbl, fill=(0, 235, 255), font=font)
                draw.rectangle((out_px - 36, pos - 6, out_px - 14, pos + 6), fill=(0, 0, 0))
                draw.text((out_px - 35, pos - 6), lbl, fill=(0, 235, 255), font=font)
        # Mark initial coarse guess with a non-obscuring hollow crosshair ring (leaves small icons clear!)
        gx = int(round((cx - x1) / max(1, x2 - x1) * (out_px - 1)))
        gy = int(round((cy - y1) / max(1, y2 - y1) * (out_px - 1)))
        r_ring = 22
        draw.ellipse((gx - r_ring, gy - r_ring, gx + r_ring, gy + r_ring), outline=(255, 190, 0), width=2)
        draw.line((gx - r_ring - 10, gy, gx - r_ring - 2, gy), fill=(255, 190, 0), width=2)
        draw.line((gx + r_ring + 2, gy, gx + r_ring + 10, gy), fill=(255, 190, 0), width=2)
        draw.line((gx, gy - r_ring - 10, gx, gy - r_ring - 2), fill=(255, 190, 0), width=2)
        draw.line((gx, gy + r_ring + 2, gx, gy + r_ring + 10), fill=(255, 190, 0), width=2)

        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), (x1, y1, x2, y2)

    def wait_for_change(
        self,
        timeout_sec: float = 0.45,
        poll_interval_sec: float = 0.045,
        min_wait_sec: float = 0.06,
        quiet_sec: float = 0.15,
    ) -> Tuple[bool, float]:
        """Adaptive settle: wait until the screen differs from the last capture and has then been still for a moment.

        Returns (changed, ms). It gives up at `timeout_sec`; a menu or page that is still moving then counts as changed.
        (Until 2026-12-22 it compared pictures of two different sizes: it never saw a change and always waited to the
        end of the timeout.)"""
        t0 = time.monotonic()
        if min_wait_sec > 0:
            time.sleep(min_wait_sec)
        if not IS_WINDOWS or self._mss_mod is None or self._last_thumb is None:
            rem = max(0.0, min(timeout_sec, 0.25) - (time.monotonic() - t0))
            if rem > 0:
                time.sleep(rem)
            return False, (time.monotonic() - t0) * 1000.0

        baseline = self._last_thumb
        deadline = t0 + max(min_wait_sec, timeout_sec)
        changed = False
        prev = baseline
        moved_at = t0
        try:
            with self._mss_mod.mss() as sct:
                monitors = sct.monitors
                idx = self.monitor_index if self.monitor_index < len(monitors) else 1
                mon = monitors[idx]
                while True:
                    raw = sct.grab(mon)
                    img = Image.frombytes("RGB", raw.size, raw.rgb)
                    cells = self._luma_cells(img)
                    now = time.monotonic()
                    changed = changed or self._cells_differ(cells, baseline)
                    if self._cells_differ(cells, prev):
                        moved_at = now
                    prev = cells
                    if (changed and now - moved_at >= quiet_sec) or now >= deadline:
                        return changed, (time.monotonic() - t0) * 1000.0
                    time.sleep(poll_interval_sec)
        except Exception as exc:
            logger.debug("wait_for_change: %s", exc)
            return changed, (time.monotonic() - t0) * 1000.0

    @staticmethod
    def _luma_cells(img: Image.Image) -> np.ndarray:
        """The frame as 480x270 brightness cells: the size every change check in this class compares."""
        return np.asarray(img.resize((480, 270), Image.Resampling.BOX).convert("L"), dtype=np.float32) / 255.0

    @staticmethod
    def _cells_differ(a: np.ndarray, b: np.ndarray) -> bool:
        if a.shape != b.shape:
            return True
        d = np.abs(a - b)
        return float(np.mean(d)) >= 0.0025 or int(np.count_nonzero(d > 0.06)) >= 18  # a blinking caret stays below this

    def execute_key_sequence(
        self,
        keys: List[str],
        interval_ms: int = 55,
        snapshot: Optional[ScreenSnapshot] = None,
    ) -> Tuple[bool, str]:
        """Execute a rapid sequence of keys/chords with foreground verification and SendInput tagging."""
        cleaned = [str(k).strip() for k in (keys or []) if str(k).strip()]
        if not cleaned:
            return False, "Empty key sequence."
        if self.dry_run or self.execution_mode == "dry_run":
            return True, f"[DRY-RUN] Would press sequence: {' -> '.join(cleaned)}"
        if not IS_WINDOWS or default_sender is None:
            return True, f"[Stub] Key sequence: {' -> '.join(cleaned)}"
        pre_note = ""
        if snapshot is not None:
            fg_ok, fg_msg = self._ensure_input_target_foreground(snapshot)
            if not fg_ok:
                return False, fg_msg
            pre_note = fg_msg
        if self.human_guard is not None:
            est_dur = len(cleaned) * (max(20, interval_ms) / 1000.0 + 0.08) + 0.30
            self.human_guard.suppress_for(est_dur)
        try:
            default_sender.modifier_guard()
            sent = default_sender.press_key_sequence(
                cleaned,
                interval_ms=max(15, min(500, int(interval_ms))),
                should_abort=(
                    (lambda: bool(self.human_guard.takeover_active))
                    if self.human_guard is not None and hasattr(self.human_guard, "takeover_active")
                    else None
                ),
            )
            msg = pre_note + f"Pressed key sequence ({sent}/{len(cleaned)}): {' -> '.join(cleaned[:8])}."
            logger.info(msg)
            return sent > 0, msg
        except Exception as exc:
            try:
                default_sender.release_all()
            except Exception:
                pass
            return False, f"Key sequence error: {exc}"

    def _render_clean_jpeg(self, img: Image.Image, max_width: int = 1920, quality: int = 88) -> bytes:
        """Encode an unannotated clean screenshot for OCR, System 2, Decision 2, and Best-of-N grounding."""
        orig_w, orig_h = img.size
        if orig_w > max_width:
            scale = max_width / float(orig_w)
            target_img = img.resize(
                (int(round(orig_w * scale)), max(1, int(round(orig_h * scale)))),
                Image.Resampling.LANCZOS,
            )
        else:
            target_img = img
        buf = io.BytesIO()
        target_img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def _compute_local_roi_diff(
        self,
        img: Image.Image,
        mon: dict,
        roi_center_px: Optional[Tuple[int, int]],
        roi_radius_px: int,
    ) -> Tuple[float, int]:
        """Compute native-resolution luminance change inside a square ROI around the clicked pixel."""
        curr_gray = np.asarray(img.convert("L"), dtype=np.int16)
        # Prefer the race-free pre-action baseline captured at execute() time when comparing an action ROI
        prev_gray = self._pre_action_gray_full if self._pre_action_gray_full is not None else self._last_gray_full
        self._last_gray_full = curr_gray
        if roi_center_px is not None:
            self._pre_action_gray_full = None
        if roi_center_px is None or prev_gray is None or prev_gray.shape != curr_gray.shape:
            return 0.0, 0
        h, w = curr_gray.shape
        lx = int(roi_center_px[0]) - int(mon["left"])
        ly = int(roi_center_px[1]) - int(mon["top"])
        if lx < 0 or ly < 0 or lx >= w or ly >= h:
            return 0.0, 0
        r = max(16, min(160, int(roi_radius_px)))
        x1, x2 = max(0, lx - r), min(w, lx + r)
        y1, y2 = max(0, ly - r), min(h, ly + r)
        if x2 <= x1 or y2 <= y1:
            return 0.0, 0
        patch_diff = np.abs(curr_gray[y1:y2, x1:x2] - prev_gray[y1:y2, x1:x2])
        # Threshold > 12 luminance levels ignores JPEG noise while catching subtle button/swatch highlights
        changed = int(np.count_nonzero(patch_diff > 12))
        ratio = float(changed) / float(max(1, patch_diff.size))
        return round(ratio, 4), changed

    def capture_snapshot(
        self,
        skip_uia: bool = False,
        roi_center_px: Optional[Tuple[int, int]] = None,
        roi_radius_px: Optional[int] = None,
        passive: bool = False,
        light: bool = False,
    ) -> Tuple[ScreenSnapshot, float]:
        """Capture the screen with its controls.

        `light`: for checks between the steps of a plan. The controls are read while the picture is taken, and the
        annotated picture (only shown to the voice model) is not drawn: about 0.18s instead of 0.28s.

        `passive`: only watching (the live feed). A passive capture leaves alone what an acting caller relies on: the
        picture its next "did my action change anything?" is measured against, where it last clicked, and which window
        its input goes to. (2026-12-22: the feed looked 2-3 times a second and used those up, so in the launcher 37% of
        the quick model's actions looked like they changed nothing, against 8% in the exam, which has no feed.)"""
        with self._capture_lock:
            t0 = time.monotonic()
            reading = None
            with self._mss_mod.mss() as sct:
                monitors = sct.monitors
                idx = self.monitor_index if self.monitor_index < len(monitors) else 1
                mon = monitors[idx]
                if light and not skip_uia:
                    reading = self._start_reading_controls(mon)
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.rgb)
            t_cap = time.monotonic()

            effective_radius = int(roi_radius_px) if roi_radius_px is not None else int(self._last_roi_radius_px)
            diff_ratio, change_blocks = self._compute_frame_diff(img, passive=passive)
            feed_gray: Optional[np.ndarray] = None
            if passive:
                feed_gray = np.asarray(img.convert("L"), dtype=np.int16)
                roi_diff, roi_changed_px = 0.0, 0
            else:
                effective_roi = roi_center_px if roi_center_px is not None else self._last_action_xy_px
                if roi_center_px is None and self._last_action_xy_px is not None:
                    self._last_action_xy_px = None
                roi_diff, roi_changed_px = self._compute_local_roi_diff(img, mon, effective_roi, effective_radius)
            cursor_px, cursor_x_norm, cursor_y_norm = self._get_cursor(mon)
            # Record the exact foreground window instance (hwnd + pid + creation time) so
            # input can be bound to identity instead of fragile title text.
            fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0) if IS_WINDOWS else 0
            fg_title = _foreground_title() if IS_WINDOWS else "Desktop"
            fg_pid = _window_process_pid(fg_hwnd) if fg_hwnd else 0
            fg_start = _process_start_time(fg_pid) if fg_pid else 0.0
            open_windows = list_open_windows()
            if skip_uia:
                window_title = fg_title or self._last_real_window_title or "Desktop"
                process_name = f"pid:{fg_pid}" if fg_pid else ""
                cursor_label = ""
                elements: List[UIElement] = []
            elif reading is not None:
                window_title, process_name, cursor_label, elements = reading()
            else:
                window_title, process_name, cursor_label, elements = self._uia_worker.extract(
                    mon_left=mon["left"],
                    mon_top=mon["top"],
                    mon_width=mon["width"],
                    mon_height=mon["height"],
                    cursor_px=cursor_px,
                )
            t_uia = time.monotonic()
            if window_title and window_title not in _AGENT_OVERLAY_TITLES and window_title not in _NON_TARGET_WINDOW_TITLES:
                self._last_app_hwnd = fg_hwnd
                if not passive:
                    self._last_real_window_title = window_title
                    self._last_real_window_hwnd = fg_hwnd
                    self._last_real_window_identity = (fg_hwnd, fg_pid, fg_start)
                feed_window = (window_title, fg_hwnd, (fg_hwnd, fg_pid, fg_start))
            else:
                feed_window = ("", 0, None)

            browser_url = ""
            dom_elements: List[BrowserDOMElement] = []
            if self.browser_dom is not None and is_chromium_window(window_title):
                browser_url, dom_elements = self.browser_dom.extract_dom(window_title)
            t_dom = time.monotonic()
            # Page text, for spotting instructions a web page aims at AI agents (browsers only: it costs ~0.1s).
            page_text: List[Tuple[str, int, int, int, int]] = []
            if not skip_uia and fg_hwnd and (is_chromium_window(window_title) or "firefox" in (window_title or "").lower()):
                page_text = self._uia_worker.page_texts(fg_hwnd, mon["left"], mon["top"], mon["width"], mon["height"])

            if self.private_app:
                img = self._apply_private_app_mask(img, mon, self.private_app)
                if self.private_app.lower() not in (window_title or "").lower():
                    elements = []
                    dom_elements = []
            img = self._redact_passwords_and_excluded_apps(img, mon, elements, self.exclude_apps)

            dom_hash = self._compute_dom_hash(window_title, elements, browser_url, dom_elements)
            modal_title = self._detect_modal_dialog(fg_hwnd, window_title, elements)
            surface = classify_surface(
                window_title=window_title,
                process_name=process_name,
                browser_url=browser_url,
                uia_count=len(elements),
                dom_count=len(dom_elements),
                width=mon["width"],
                height=mon["height"],
            )
            if not passive:
                self._last_roi_radius_px = surface.verify_roi_radius_px
            clean_jpeg = self._render_clean_jpeg(img)
            som_jpeg = clean_jpeg if light else self._render_som_grid_and_ring_jpeg(
                img=img,
                elements=elements,
                mon_left=mon["left"],
                mon_top=mon["top"],
                cursor_x_norm=cursor_x_norm,
                cursor_y_norm=cursor_y_norm,
            )
            t_end = time.monotonic()
            self.last_capture_timings = {
                "capture_ms": round((t_cap - t0) * 1000.0, 1),
                "uia_ms": round((t_uia - t_cap) * 1000.0, 1),
                "dom_ms": round((t_dom - t_uia) * 1000.0, 1),
                "render_ms": round((t_end - t_dom) * 1000.0, 1),
                "total_ms": round((t_end - t0) * 1000.0, 1),
            }
            logger.debug(
                "Captured '%s' [%s] (%d UIA, %d DOM, cursor=(%s,%s) '%s', diff=%.4f, roi=%.4f/%dpx) in %.0fms",
                window_title,
                surface.surface_kind,
                len(elements),
                len(dom_elements),
                cursor_x_norm,
                cursor_y_norm,
                cursor_label,
                diff_ratio,
                roi_diff,
                roi_changed_px,
                (time.monotonic() - t0) * 1000.0,
            )

            snapshot = ScreenSnapshot(
                timestamp=time.time(),
                window_title=window_title,
                process_name=process_name,
                browser_url=browser_url,
                modal_dialog_title=modal_title,
                mon_left=mon["left"],
                mon_top=mon["top"],
                width=mon["width"],
                height=mon["height"],
                cursor_px=cursor_px,
                cursor_x_norm=cursor_x_norm,
                cursor_y_norm=cursor_y_norm,
                cursor_element_label=cursor_label,
                frame_diff_ratio=diff_ratio,
                visual_change_blocks=change_blocks,
                local_roi_diff=roi_diff,
                local_roi_changed_pixels=roi_changed_px,
                surface_kind=surface.surface_kind,
                grounding_strategy=surface.grounding_strategy,
                surface_hint=surface.prompt_hint,
                elements=elements,
                page_text=page_text,
                dom_elements=dom_elements,
                open_windows=open_windows,
                dom_hash=dom_hash,
                som_jpeg_bytes=som_jpeg,
                clean_jpeg_bytes=clean_jpeg,
            )
            if passive and feed_gray is not None and self._feed_thumb is not None:
                self._feed_state = (snapshot.timestamp, self._feed_thumb, feed_gray, *feed_window)
            return snapshot, diff_ratio

    def _start_reading_controls(self, mon: Dict[str, int]) -> Callable[[], Tuple[str, str, str, List[UIElement]]]:
        """Read the controls in the background; the returned function waits for them."""
        cursor_px = self._get_cursor(mon)[0]
        box: Dict[str, Any] = {}

        def read() -> None:
            box["r"] = self._uia_worker.extract(
                mon_left=mon["left"], mon_top=mon["top"], mon_width=mon["width"], mon_height=mon["height"], cursor_px=cursor_px)

        th = threading.Thread(target=read, name="read-controls", daemon=True)
        th.start()

        def wait() -> Tuple[str, str, str, List[UIElement]]:
            th.join(1.5)
            return box.get("r") or (_foreground_title() if IS_WINDOWS else "Desktop", "unknown", "", [])

        return wait

    def quick_look(self) -> ScreenSnapshot:
        """The screen and its controls, as fast as they can be read (between the steps of a plan)."""
        return self.capture_snapshot(light=True)[0]

    def adopt_snapshot(self, snapshot: Optional[ScreenSnapshot]) -> bool:
        """Act on a picture the watching feed took: from now on changes are measured against it, and input goes to its window."""
        with self._capture_lock:
            state = getattr(self, "_feed_state", None)
            if snapshot is None or state is None or state[0] != snapshot.timestamp:
                return False
            _, self._last_thumb, self._last_gray_full, title, hwnd, identity = state
            self._pre_action_gray_full = None
            self._last_action_xy_px = None
            if title:
                self._last_real_window_title, self._last_real_window_hwnd = title, hwnd
                self._last_real_window_identity = identity
            return True

    def leave_own_overlay(self) -> bool:
        """The user just typed to the agent, so its own text box has the keyboard: give it back to the app they were in.

        Without this the first step of the task is planned on the agent's own floating window."""
        if not IS_WINDOWS or _foreground_title() not in _AGENT_OVERLAY_WINDOW_TITLES:
            return False
        for w in list_open_windows():
            if w.hwnd == self._last_app_hwnd and not w.is_minimized:
                if any(a in w.title.lower() for a in self.exclude_apps):
                    return False
                return bool(_focus_window_hwnd(w.hwnd, w.title)[0])
        return False

    @staticmethod
    def _redact_passwords_and_excluded_apps(
        img: Image.Image,
        mon: dict,
        elements: List[UIElement],
        exclude_apps: List[str],
    ) -> Image.Image:
        """Mask password fields and any --exclude-app windows before JPEG encoding."""
        draw = ImageDraw.Draw(img)
        for el in elements:
            if el.name == "[PASSWORD FIELD - REDACTED]":
                x1 = max(0, el.bbox.left - int(mon["left"]))
                y1 = max(0, el.bbox.top - int(mon["top"]))
                x2 = min(img.width, el.bbox.right - int(mon["left"]))
                y2 = min(img.height, el.bbox.bottom - int(mon["top"]))
                if x2 > x1 and y2 > y1:
                    draw.rectangle((x1, y1, x2, y2), fill=(15, 18, 24))
        if exclude_apps and sys.platform == "win32":
            try:
                import ctypes.wintypes as wintypes

                layers = []  # top window first, as EnumWindows lists them
                for w in list_open_windows():
                    rect = wintypes.RECT()
                    if w.is_minimized or not ctypes.windll.user32.GetWindowRect(w.hwnd, ctypes.byref(rect)):
                        continue
                    box = (int(rect.left) - int(mon["left"]), int(rect.top) - int(mon["top"]),
                           int(rect.right) - int(mon["left"]), int(rect.bottom) - int(mon["top"]))
                    layers.append((box, any(ex in w.title.lower() for ex in exclude_apps)))
                mask = excluded_area_mask(layers, img.size)
                if mask is not None:
                    img.paste((15, 18, 24), mask=mask)
            except Exception:
                # Unsure what is visible: hide the whole screen rather than show an excluded app.
                img.paste((15, 18, 24), (0, 0, img.width, img.height))
        return img

    @staticmethod
    def _apply_private_app_mask(img: Image.Image, mon: dict, app_query: str) -> Image.Image:
        """Private Single-App Mode: mask everything outside the chosen app window to dark gray."""
        if sys.platform != "win32":
            return img
        try:
            import ctypes.wintypes as wintypes

            q = app_query.lower()
            target_hwnd = None
            for w in list_open_windows():
                if q in w.title.lower() and not w.is_minimized:
                    target_hwnd = w.hwnd
                    break
            masked = Image.new("RGB", img.size, (16, 18, 24))
            if target_hwnd is None:
                return masked
            rect = wintypes.RECT()
            if not ctypes.windll.user32.GetWindowRect(target_hwnd, ctypes.byref(rect)):
                return masked
            x1 = max(0, int(rect.left) - int(mon["left"]))
            y1 = max(0, int(rect.top) - int(mon["top"]))
            x2 = min(img.width, int(rect.right) - int(mon["left"]))
            y2 = min(img.height, int(rect.bottom) - int(mon["top"]))
            if x2 > x1 + 10 and y2 > y1 + 10:
                crop = img.crop((x1, y1, x2, y2))
                masked.paste(crop, (x1, y1))
            return masked
        except Exception:
            return img

    def _compute_frame_diff(self, img: Image.Image, passive: bool = False) -> Tuple[float, int]:
        """Compare img with the previous frame -> (frame_diff_ratio, changed_block_count).

        The frame is reduced to 480x270 luminance cells (4x4 source pixels per cell) with box
        averaging, so a thin 1px stroke on a flat background still shifts every cell it crosses
        by ~0.2 instead of being averaged away. `frame_diff_ratio` measures global magnitude;
        `changed_block_count` counts cells whose luminance moved perceptibly (>0.03), which
        catches localized edits (a Pencil line, a typed glyph, one tile moving) while ignoring a
        blinking caret-sized speck.

        `passive`: compare with the feed's own previous frame and leave the acting caller's frame alone.
        """
        cells = self._luma_cells(img)
        slot = "_feed_thumb" if passive else "_last_thumb"
        before = getattr(self, slot, None)
        setattr(self, slot, cells)
        if before is None or before.shape != cells.shape:
            return 1.0, int(cells.size)
        abs_diff = np.abs(cells - before)
        mean_diff = float(np.mean(abs_diff))
        flat = abs_diff.ravel()
        top_k = np.partition(flat, -32)[-32:]
        local_peak = float(np.mean(top_k))
        changed_blocks = int(np.count_nonzero(abs_diff > 0.03))
        return max(mean_diff, local_peak * 0.05), changed_blocks

    @staticmethod
    def _detect_modal_dialog(fg_hwnd: int, window_title: str, elements: List[UIElement]) -> str:
        """Fast <1ms detection of modal/save/confirm dialogs so queued clicks never hit behind a popup."""
        tlow = (window_title or "").strip().lower()
        dialog_title_hints = (
            "enregistrer sous",
            "save as",
            "ouvrir",
            "open file",
            "confirmer",
            "confirm save",
            "voulez-vous enregistrer",
            "do you want to save",
        )
        if any(h in tlow for h in dialog_title_hints):
            return window_title
        if IS_WINDOWS and fg_hwnd:
            try:
                cls_buf = ctypes.create_unicode_buffer(128)
                ctypes.windll.user32.GetClassNameW(fg_hwnd, cls_buf, 128)
                if cls_buf.value == "#32770":
                    return window_title or "Dialog"
            except Exception:
                pass
        # Embedded XAML/ContentDialog inside the same window (e.g. Win11 Paint "Voulez-vous enregistrer?")
        btn_names = {(el.name or "").strip().lower() for el in elements if el.control_type in {"Button", "MenuItem"}}
        modal_markers = {
            "ne pas enregistrer",
            "don't save",
            "discard changes",
            "remplacer le fichier",
            "replace the file",
        }
        if btn_names & modal_markers:
            return f"{window_title} [Save/Confirm Dialog]"
        return ""

    def _compute_dom_hash(
        self,
        window_title: str,
        elements: List[UIElement],
        browser_url: str = "",
        dom_elements: Optional[List[BrowserDOMElement]] = None,
    ) -> str:
        sig = [window_title, browser_url]
        for de in (dom_elements or []):
            sig.append(f"DOM|{de.tag}|{de.name}|{de.value}|{de.x // 8},{de.y // 8}")
        for el in elements:
            sel_s = "S" if el.is_selected is True else ("U" if el.is_selected is False else "")
            sig.append(
                f"{el.control_type}|{el.name}|{el.value}|{el.automation_id}|{'1' if el.is_enabled else '0'}|{sel_s}|"
                f"{el.bbox.left // 8},{el.bbox.top // 8},{el.bbox.right // 8},{el.bbox.bottom // 8}"
            )
        return hashlib.sha1("\n".join(sig).encode("utf-8")).hexdigest()

    def _render_som_grid_and_ring_jpeg(
        self,
        img: Image.Image,
        elements: List[UIElement],
        mon_left: int,
        mon_top: int,
        cursor_x_norm: Optional[int],
        cursor_y_norm: Optional[int],
    ) -> bytes:
        orig_w, orig_h = img.size
        scale = min(1.0, self.max_frame_width / max(1, orig_w))
        if scale < 1.0:
            resized = img.resize(
                (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
                Image.Resampling.LANCZOS,
            )
        else:
            resized = img.copy()

        rw, rh = resized.size
        draw = ImageDraw.Draw(resized)
        font = ImageFont.load_default()

        # Labeled 0..1000 cyan rulers on ALL FOUR edges for accurate right/bottom coordinate reading
        for tick in range(100, 1000, 100):
            tx = int(round(tick / 1000.0 * (rw - 1)))
            ty = int(round(tick / 1000.0 * (rh - 1)))
            lbl = str(tick)
            # Top edge
            draw.line([(tx, 0), (tx, 8)], fill=(0, 220, 255), width=1)
            draw.text((min(rw - 24, tx + 2), 1), lbl, fill=(0, 220, 255), font=font)
            # Bottom edge
            draw.line([(tx, rh - 9), (tx, rh - 1)], fill=(0, 220, 255), width=1)
            draw.text((min(rw - 24, tx + 2), max(0, rh - 19)), lbl, fill=(0, 220, 255), font=font)
            # Left edge
            draw.line([(0, ty), (8, ty)], fill=(0, 220, 255), width=1)
            draw.text((2, min(rh - 12, ty + 2)), lbl, fill=(0, 220, 255), font=font)
            # Right edge
            draw.line([(rw - 9, ty), (rw - 1, ty)], fill=(0, 220, 255), width=1)
            draw.text((max(0, rw - 28), min(rh - 12, ty + 2)), lbl, fill=(0, 220, 255), font=font)

        # Draw Set-of-Mark badges for up to 65 top UIA elements (keep canvas readable)
        for el in elements[:65]:
            x1 = int(round((el.bbox.left - mon_left) * scale))
            y1 = int(round((el.bbox.top - mon_top) * scale))
            x2 = int(round((el.bbox.right - mon_left) * scale))
            y2 = int(round((el.bbox.bottom - mon_top) * scale))

            draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64), width=1)
            tag = str(el.id)
            badge_w = 8 + 6 * len(tag)
            badge_h = 13
            bx1 = max(0, min(rw - badge_w - 1, x1))
            by1 = max(0, min(rh - badge_h - 1, y1 - badge_h))
            draw.rectangle([bx1, by1, bx1 + badge_w, by1 + badge_h], fill=(20, 20, 20))
            draw.text((bx1 + 3, by1 + 1), tag, fill=(255, 230, 0), font=font)

        # Non-obscuring hollow ring around the cursor (keeps 18px icons completely visible inside!)
        if cursor_x_norm is not None and cursor_y_norm is not None:
            cx = int(round(cursor_x_norm / 1000.0 * (rw - 1)))
            cy = int(round(cursor_y_norm / 1000.0 * (rh - 1)))
            draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=(0, 255, 110), width=2)

        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
        return buf.getvalue()

    @staticmethod
    def _label_tokens(text: str) -> set[str]:
        import re
        raw = re.sub(r"^(button|splitbutton|menuitem|tabitem|listitem|treeitem|dataitem|hyperlink|edit|spinner|combobox|checkbox|radiobutton)\s*:\s*", "", (text or "").strip().lower())
        return {t for t in re.findall(r"[^\W_]+", raw) if len(t) >= 2}

    def verify_and_retarget_layout(
        self,
        cx: int,
        cy: int,
        target_label: str,
        snapshot: ScreenSnapshot,
    ) -> Tuple[bool, int, int, str]:
        """HCU-style Pre-Input Layout Guard: verify live UIA under (cx, cy) before clicking.

        If the UI shifted (toast closed, sidebar moved), auto-retarget to the element's new
        bounding box or block the stale click rather than clicking the wrong control.
        """
        want_tokens = self._label_tokens(target_label)
        if not want_tokens:
            return True, cx, cy, ""
        # inspect_point_label returns (window title, "Type: name"); the control is the second part.
        _, live_name = self.inspect_point_label(cx, cy)
        if not live_name:
            # Custom canvas / non-UIA surface — allow click
            return True, cx, cy, ""
        live_tokens = self._label_tokens(live_name)
        if not live_tokens or (want_tokens & live_tokens):
            return True, cx, cy, ""

        # Layout drift detected! Re-scan live UIA elements to find the button's new position.
        try:
            _, _, _, fresh_els = self._uia_worker.extract(
                mon_left=snapshot.mon_left,
                mon_top=snapshot.mon_top,
                mon_width=snapshot.width,
                mon_height=snapshot.height,
                cursor_px=(cx, cy),
            )
            best_el = None
            best_overlap = 0.0
            best_rank: Tuple[float, int] = (0.0, 0)
            for el in fresh_els:
                etoks = self._label_tokens(el.name)
                if not etoks:
                    continue
                overlap = len(want_tokens & etoks) / float(max(len(want_tokens), len(etoks)))
                nx, ny = el.bbox.center
                dist = abs(nx - cx) + abs(ny - cy)
                if overlap >= 0.5 and dist <= 8:
                    return True, cx, cy, ""  # the target has not moved
                # Several controls can share a name (a link inside its list row): take the nearest.
                if overlap > 0 and (overlap, -dist) > best_rank:
                    best_rank = (overlap, -dist)
                    best_overlap = overlap
                    best_el = el
            if best_el is not None and best_overlap >= 0.5:
                nx, ny = best_el.bbox.center
                if abs(nx - cx) <= 4 and abs(ny - cy) <= 4:
                    return True, nx, ny, ""
                note = f"[LayoutGuard retargeted '{target_label}' ({cx},{cy})->({nx},{ny})] "
                logger.info(note.strip())
                return True, nx, ny, note
        except Exception as exc:
            logger.debug("LayoutGuard re-scan failed: %s", exc)

        return (
            False,
            cx,
            cy,
            f"LAYOUT_DRIFT_BLOCKED: '{target_label}' moved/disappeared; ({cx},{cy}) now holds '{live_name}'.",
        )

    def _resolve_xy(self, decision: Decision, snapshot: ScreenSnapshot) -> Optional[Tuple[int, int]]:
        el = snapshot.get_element(decision.target_element_id)
        if el is not None:
            return el.bbox.center
        if decision.x_norm is not None and decision.y_norm is not None:
            return snapshot.norm_to_screen_xy(decision.x_norm, decision.y_norm)
        return None

    def _remember_real_foreground(self) -> None:
        hwnd = _get_foreground_hwnd()
        title = _foreground_title()
        if title and title not in _AGENT_OVERLAY_TITLES and title not in _NON_TARGET_WINDOW_TITLES:
            self._last_real_window_title = title
            if hwnd:
                pid = _window_process_pid(hwnd)
                start_time = _process_start_time(pid) if pid else 0.0
                self._last_real_window_identity = (hwnd, pid, start_time)
                self._last_real_window_hwnd = hwnd

    def _find_window_by_identity(
        self, hwnd: int, pid: int, start_time: float, windows: Optional[List[WindowInfo]] = None
    ) -> Optional[WindowInfo]:
        """Find the exact window instance matching hwnd + pid + creation time.

        Falls back to hwnd-only match if the pid/start_time can't be re-verified
        (process may have been queried with limited rights), but only accepts a
        live window whose title hasn't become an agent overlay.
        """
        wins = list_open_windows() if windows is None else windows
        for w in wins:
            if w.hwnd == hwnd:
                # Identity match preferred; hwnd-only accepted as a live fallback.
                if pid and start_time and (w.pid != pid or abs(w.start_time - start_time) > 0.01):
                    continue  # same hwnd but a different process instance now
                return w
        return None

    def _ensure_input_target_foreground(self, snapshot: ScreenSnapshot) -> Tuple[bool, str]:
        """Route synthetic input to the real window the snapshot represents.

        Observation and execution are separated by model latency; in that gap one of our own
        floating overlays or another window can own the foreground. Input sent blindly would then
        land on the wrong window. Before injecting input, verify that the window the snapshot
        observed is foreground and re-activate it if it is not.

        Targeting is bound to the exact OS window instance (hwnd + pid + process creation time),
        not to title text, so retyping/clicking never lands on a different window that happens
        to share the same title.
        """
        if sys.platform != "win32":
            return True, ""
        last_title = getattr(self, "_last_real_window_title", "")
        title = resolve_input_window_title(snapshot.window_title, last_title)
        if not title:
            return True, ""

        # Prefer identity-based targeting: the hwnd/pid/start_time captured with the snapshot.
        identity = getattr(self, "_last_real_window_identity", None)
        target: Optional[WindowInfo] = None
        if identity:
            hwnd, pid, start_time = identity
            target = self._find_window_by_identity(hwnd, pid, start_time, snapshot.open_windows or None)
        if target is None:
            # Fall back to exact title search (e.g. identity was never captured).
            target = _find_window_by_exact_title(title, snapshot.open_windows or None)
        if target is None:
            target = _find_window_by_exact_title(title)
        if target is None:
            # Stale/unknown title (e.g. a dialog just replaced the window): never guess.
            return True, ""

        # Verify the located window is still the same instance before activating.
        if identity and (target.pid != identity[1] or abs(target.start_time - identity[2]) > 0.01):
            return (
                False,
                f"Refused to send input: window '{target.title}' is a different process instance "
                f"than the one observed (pid {target.pid} vs {identity[1]}).",
            )

        cur_fg = _get_foreground_hwnd()
        if cur_fg == target.hwnd:
            return True, ""
        # CRITICAL: If the foreground window belongs to the SAME process (PID), it is a popup,
        # dropdown menu, or modal owned by the target app (e.g. Chrome profile switcher, WPS New menu).
        # Re-activating the parent window behind it would dismiss the popup! Leave it foreground.
        if cur_fg and target.pid and _window_process_pid(cur_fg) == target.pid:
            return True, ""
        ok, detail = _focus_window_hwnd(target.hwnd, target.title)
        if not ok:
            return False, f"Refused to send input: could not activate target window '{target.title}' ({detail})."
        self._last_real_window_title = target.title
        pid = _window_process_pid(target.hwnd)
        start_time = _process_start_time(pid) if pid else 0.0
        self._last_real_window_identity = (target.hwnd, pid, start_time)
        self._last_real_window_hwnd = target.hwnd
        note = f"Re-activated '{target.title}' before input ({detail})."
        logger.info(note)
        return True, note

    def execute(self, decision: Decision, snapshot: ScreenSnapshot) -> Tuple[bool, str]:
        """Execute a validated Decision strictly sequentially on Windows."""
        if self.human_guard is not None:
            with self.human_guard.agent_acting():
                return self._execute_inner(decision, snapshot)
        return self._execute_inner(decision, snapshot)

    def _execute_inner(self, decision: Decision, snapshot: ScreenSnapshot) -> Tuple[bool, str]:
        if self.dry_run or self.execution_mode in {"dry_run", "guide"}:
            xy = self._resolve_xy(decision, snapshot)
            if xy is not None and self.screen_hud is not None:
                try:
                    xn = int(round((xy[0] - snapshot.mon_left) / max(1, snapshot.width) * 1000.0))
                    yn = int(round((xy[1] - snapshot.mon_top) / max(1, snapshot.height) * 1000.0))
                    col = "#22C55E" if self.execution_mode == "guide" else "#F59E0B"
                    prefix = "GUIDE" if self.execution_mode == "guide" else "DRY-RUN"
                    self.screen_hud.show_annotation(
                        shape="pointer" if self.execution_mode == "guide" else "circle",
                        x_norm=xn,
                        y_norm=yn,
                        label=f"{prefix}: {decision.target_label or decision.action.value}",
                        color=col,
                        duration_sec=5.0,
                    )
                except Exception:
                    pass
            mode_tag = "GUIDE" if self.execution_mode == "guide" else "DRY-RUN"
            msg = (
                f"[{mode_tag}] Highlighted {decision.action.value} "
                f"target={decision.target_element_id} label={decision.target_label!r} xy=({decision.x_norm},{decision.y_norm})"
            )
            logger.info(msg)
            return True, msg
        if self.execution_mode == "background" and decision.action in {ActionType.CLICK, ActionType.TYPE}:
            xy = self._resolve_xy(decision, snapshot)
            if xy is None:
                return False, "Background mode requires a resolved UIA element."
            text_val = (decision.text or "") if decision.action == ActionType.TYPE else None
            ok, msg = self._uia_worker.invoke_background(xy[0], xy[1], text_value=text_val)
            logger.info(msg)
            return ok, msg
        if False:
            msg = (
                f"[DRY RUN] Would execute {decision.action.value} "
                f"target={decision.target_element_id} xy=({decision.x_norm},{decision.y_norm}) "
                f"text={decision.text!r} hotkey={decision.hotkey} win={decision.window_title_query!r}"
            )
            logger.info(msg)
            return True, msg

        action = decision.action
        pre_note = ""
        if action != ActionType.TYPE:
            self._continuing_typing = False
        sender = getattr(self, "_input_sender", default_sender)
        if action in {
            ActionType.MOVE,
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.DRAG,
            ActionType.TYPE,
            ActionType.HOTKEY,
            ActionType.SCROLL,
        }:
            fg_ok, fg_note = self._ensure_input_target_foreground(snapshot)
            if not fg_ok:
                logger.warning(fg_note)
                return False, fg_note
            if fg_note:
                pre_note = fg_note + " "

        try:
            if action == ActionType.LAUNCH_APP:
                target = (decision.app_or_url or "").strip()
                if not target:
                    return False, "Missing app_or_url for launch_app."
                ok, msg = self._launch_app(target)
                if ok:
                    self._remember_real_foreground()
                logger.info(msg)
                return ok, msg

            if action == ActionType.FOCUS_WINDOW:
                query = (decision.window_title_query or "").strip()
                if not query:
                    return False, "Missing window_title_query for focus_window."
                ok, msg = self._focus_window(query, snapshot.open_windows)
                if ok:
                    self._remember_real_foreground()
                logger.info(msg)
                return ok, msg

            if action == ActionType.CLOSE_WINDOW:
                query = (decision.window_title_query or "").strip()
                if not query:
                    return False, "Missing window_title_query for close_window."
                ok, msg = self._close_windows(query, close_all=decision.close_all_matches)
                logger.info(msg)
                return ok, msg

            if action == ActionType.MINIMIZE_WINDOW:
                query = (decision.window_title_query or "").strip()
                ok, msg = self._show_window_state(query, SW_MINIMIZE, "Minimized")
                logger.info(msg)
                return ok, msg

            if action == ActionType.MAXIMIZE_WINDOW:
                query = (decision.window_title_query or "").strip()
                ok, msg = self._show_window_state(query, SW_MAXIMIZE, "Maximized")
                logger.info(msg)
                return ok, msg

            if action == ActionType.MOVE:
                xy = self._resolve_xy(decision, snapshot)
                if xy is None:
                    return False, "No target element or coordinates for move."
                
                sender.move_mouse(xy[0], xy[1])
                self._pre_action_gray_full = self._last_gray_full
                self._last_action_xy_px = (xy[0], xy[1])
                msg = pre_note + f"Moved cursor to ({xy[0]}, {xy[1]}) [{decision.target_label}]."
                logger.info(msg)
                return True, msg

            if action in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK}:
                xy = self._resolve_xy(decision, snapshot)
                if xy is None:
                    return False, f"No target element or coordinates for {action.value}."
                cx, cy = xy
                # Hard safety guard: NEVER accidentally click a main application's top-right Close/Fermer X button!
                close_block = self._check_reckless_close_click(decision, snapshot, cx, cy)
                if close_block:
                    logger.warning(close_block)
                    return False, close_block
                if decision.target_element_id is not None and decision.target_label:
                    lg_ok, cx, cy, lg_note = self.verify_and_retarget_layout(cx, cy, decision.target_label, snapshot)
                    if not lg_ok:
                        logger.warning(lg_note)
                        return False, lg_note
                    pre_note = pre_note + lg_note
                if self.screen_hud is not None:
                    try:
                        self.screen_hud.flash_click(cx, cy, decision.target_label)
                    except Exception:
                        pass
                
                sender.modifier_guard()
                if decision.input_target_hwnd is not None:
                    require_on_target(
                        sender,
                        _get_foreground_hwnd,
                        ctypes.windll.user32.WindowFromPoint,
                        decision.input_target_hwnd,
                        decision.input_target_pid or 0,
                        decision.input_target_start_time or 0.0,
                        cx, cy, kind="click",
                    )
                self._pre_action_gray_full = self._last_gray_full
                if action == ActionType.DOUBLE_CLICK:
                    sender.click_mouse(cx, cy, button="left", double=True)
                elif action == ActionType.RIGHT_CLICK:
                    sender.click_mouse(cx, cy, button="right")
                else:
                    sender.click_mouse(cx, cy, button="left")
                self._last_action_xy_px = (cx, cy)
                msg = pre_note + f"{action.value} at ({cx}, {cy}) [{decision.target_label}]."
                logger.info(msg)
                return True, msg

            if action == ActionType.DRAG:
                start_xy = self._resolve_xy(decision, snapshot)
                if start_xy is None or decision.drag_to_x_norm is None or decision.drag_to_y_norm is None:
                    return False, "Drag requires start target/coordinates and drag_to_x_norm/drag_to_y_norm."
                end_xy = snapshot.norm_to_screen_xy(decision.drag_to_x_norm, decision.drag_to_y_norm)
                if self.human_guard is not None:
                    self.human_guard.suppress_for(0.75)
                
                sender.modifier_guard()
                if decision.input_target_hwnd is not None:
                    require_on_target(
                        sender,
                        _get_foreground_hwnd,
                        ctypes.windll.user32.WindowFromPoint,
                        decision.input_target_hwnd,
                        decision.input_target_pid or 0,
                        decision.input_target_start_time or 0.0,
                        start_xy[0], start_xy[1], kind="drag",
                    )
                self._pre_action_gray_full = self._last_gray_full
                sender.drag_mouse(start_xy[0], start_xy[1], end_xy[0], end_xy[1], duration=0.35)
                self._last_action_xy_px = (end_xy[0], end_xy[1])
                msg = pre_note + f"Dragged from {start_xy} to {end_xy}."
                logger.info(msg)
                return True, msg

            if action == ActionType.TYPE:
                
                sender.modifier_guard()
                xy = self._resolve_xy(decision, snapshot)
                if xy is not None:
                    sender.click_mouse(xy[0], xy[1], button="left")
                    time.sleep(0.06)
                text = decision.text or ""
                # A form box that already holds something is replaced, not added to: "2" after "1" would become "12".
                # Typing again right after our own typing, without picking a field, still continues that text.
                fresh = xy is not None or not getattr(self, "_continuing_typing", False)
                field = self._uia_worker.focused_field() if text and fresh else None
                if not isinstance(field, dict):
                    field = None

                def clear_field() -> None:
                    sender.hotkey(["ctrl", "a"])
                    time.sleep(0.04)
                    sender.press_key("backspace")
                    sender.release_key("backspace")
                    time.sleep(0.04)

                if decision.clear_first or (field is not None and field["value"].strip()):
                    clear_field()
                if text:
                    win_low = (snapshot.window_title or "").lower()
                    use_paste = (
                        len(text) > 12
                        or "\\" in text
                        or "\n" in text
                        or bool(getattr(snapshot, "modal_dialog_title", ""))
                        or any(k in win_low for k in ("notepad", "bloc-notes", "wordpad"))
                    )
                    if use_paste and sys.platform == "win32":
                        pasted = self._paste_unicode(text, sender=sender)
                        if not pasted:
                            sender.type_text(text)
                    else:
                        sender.type_text(text)
                self._continuing_typing = True
                field_note = ""
                if field is not None:
                    time.sleep(0.08)
                    after = self._uia_worker.focused_field()
                    if after is not None and after["type"] == "Spinner" and after["value"].strip() != text.strip():
                        clear_field()
                        sender.type_text(text)
                        time.sleep(0.08)
                        after = self._uia_worker.focused_field()
                        if after is not None and after["value"].strip() != text.strip():
                            return False, pre_note + f"The number box shows '{after['value'][:20]}' instead of '{text[:20]}'."
                    if after is not None:
                        field_note = f" Field now holds '{after['value'][:60]}'."
                if decision.press_enter:
                    time.sleep(0.05)
                    sender.press_key("enter")
                    sender.release_key("enter")
                msg = pre_note + f"Typed {len(text)} chars" + (" + Enter" if decision.press_enter else "") + "." + field_note
                logger.info(msg)
                return True, msg

            if action == ActionType.HOTKEY:
                keys = _normalize_hotkey_keys(decision.hotkey or [])
                if not keys:
                    return False, "Empty hotkey list."
                hk_block = self._check_reckless_close_hotkey(decision, keys)
                if hk_block:
                    logger.warning(hk_block)
                    return False, hk_block
                
                sender.modifier_guard()
                if decision.input_target_hwnd is not None:
                    require_on_target(
                        sender,
                        _get_foreground_hwnd,
                        ctypes.windll.user32.WindowFromPoint,
                        decision.input_target_hwnd,
                        decision.input_target_pid or 0,
                        decision.input_target_start_time or 0.0,
                        0, 0, kind="hotkey",
                    )
                sender.hotkey(keys)
                msg = pre_note + f"Pressed hotkey {'+'.join(keys)} (tagged SendInput)."
                logger.info(msg)
                return True, msg

            if action == ActionType.SCROLL:
                xy = self._resolve_xy(decision, snapshot)
                
                if xy is not None:
                    sender.move_mouse(xy[0], xy[1])
                delta = decision.scroll_delta or -450
                sender.scroll_mouse(delta, xy[0] if xy else None, xy[1] if xy else None)
                msg = pre_note + f"Scrolled by {delta}."
                logger.info(msg)
                return True, msg

            if action == ActionType.WAIT:
                time.sleep(0.8)
                return True, "Waited 0.8s."

            return False, f"No OS execution needed for {action.value}."
        except WinInputError as exc:
            # Off-target or user-held modifier: release everything the agent holds so
            # no key/button stays down, then refuse the action.
            try:
                released = sender.release_all()
            except Exception:
                released = []
            logger.warning("Input refused (%s); released held keys/buttons: %s", exc, released)
            return False, f"Input refused: {exc} (released {released})"
        except Exception as exc:
            return False, f"Execution error: {exc}"

    @staticmethod
    def _spawn_target(target: str) -> Tuple[bool, str]:
        try:
            # Handle "exe path/to/file" cleanly instead of passing the whole string to start/ShellExecute
            t = (target or "").strip()
            if (
                " " in t
                and not t.lower().startswith(("http://", "https://", "ms-"))
                and not os.path.exists(t)
            ):
                parts = t.split(None, 1)
                if len(parts) == 2 and parts[0].lower().endswith(".exe"):
                    arg = parts[1].strip().strip('"')
                    subprocess.Popen(
                        [parts[0], arg],
                        shell=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return True, f"Launched '{parts[0]}' with argument '{arg}'."
            os.startfile(target)  # type: ignore[attr-defined]
            return True, f"Launched '{target}' via ShellExecute."
        except Exception:
            try:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", target],
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True, f"Launched '{target}' via Windows start."
            except Exception as exc:
                return False, f"Failed to launch '{target}': {exc}"

    @staticmethod
    def _open_url_in_browser_window(browser: WindowInfo, url: str) -> Tuple[bool, str]:
        """Focus an already-open browser window and open url in a new tab there (no new browser instance)."""
        ok, detail = _focus_window_hwnd(browser.hwnd, browser.title)
        if not ok:
            return False, detail
        time.sleep(0.22)
        try:
            import keyboard as _kb  # type: ignore

            _kb.send("ctrl+t")
            time.sleep(0.28)
            _kb.write(url, delay=0.004)
            time.sleep(0.10)
            _kb.send("enter")
            time.sleep(0.20)
        except Exception as exc:
            return False, f"could not type URL via keyboard: {exc}"
        return (
            True,
            f"Reused existing browser window '{browser.title}': opened '{url}' in a new tab (no new browser instance).",
        )

    @staticmethod
    def _launch_app(target: str) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return True, f"[Stub] Launched {target}"
        target = (target or "").strip().strip('"')
        if not target:
            return False, "Missing app_or_url for launch_app."

        # 1. URLs: reuse an already-open browser window as a new tab instead of spawning another browser.
        if _is_url_target(target):
            browser = _find_existing_browser_window()
            if browser is not None:
                ok, msg = WindowsBridge._open_url_in_browser_window(browser, target)
                if ok:
                    return True, msg
                logger.warning("Reusing existing browser failed (%s); falling back to ShellExecute.", msg)
            return WindowsBridge._spawn_target(target)

        # 2. Apps: if a matching window is already open, focus it instead of launching a duplicate instance.
        if _is_app_token(target):
            matches = match_windows(target, list_open_windows())
            if matches:
                best = matches[0]
                ok, detail = _focus_window_hwnd(best.hwnd, best.title)
                if ok:
                    unsaved_hint = ""
                    tl = (best.title or "").lstrip()
                    if tl.startswith("*") or any(
                        k in tl.lower() for k in ("bloc-notes", "notepad", "wordpad", "paint")
                    ):
                        if tl.startswith("*"):
                            unsaved_hint = (
                                " WARNING: Existing window has unsaved edits ('*' in title) — "
                                "press Ctrl+N before typing/saving a new document so user text is NOT overwritten!"
                            )
                    return (
                        True,
                        f"Reused existing window '{best.title}' for '{target}' — {detail}; "
                        f"did NOT launch a new instance.{unsaved_hint}",
                    )
                return (
                    False,
                    f"Found existing window '{best.title}' for '{target}' but could not bring it to the foreground "
                    f"({detail}). Refusing to launch a duplicate instance.",
                )

        # 3. Nothing open: actually launch, then wait briefly for its window and bring it to the foreground.
        ok, msg = WindowsBridge._spawn_target(target)
        if not ok:
            return False, msg
        if _is_app_token(target):
            deadline = time.time() + 1.4
            while time.time() < deadline:
                time.sleep(0.15)
                fresh = match_windows(target)
                if fresh:
                    fok, _detail = _focus_window_hwnd(fresh[0].hwnd, fresh[0].title)
                    if fok:
                        return True, f"{msg} New window '{fresh[0].title}' is now in the foreground."
                    break
        return True, msg

    @staticmethod
    def _focus_window(query: str, open_windows: List[WindowInfo]) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return True, f"[Stub] Focused {query}"
        query = (query or "").strip().strip('"')
        if not query:
            return False, "Missing window_title_query for focus_window."
        windows = list_open_windows()
        matches = match_windows(query, windows)
        if not matches:
            titles = ", ".join(f"'{w.title[:40]}'" for w in windows[:8]) or "(none)"
            return False, f"No open window matching '{query}'. Currently open: {titles}."
        match = matches[0]
        ok, detail = _focus_window_hwnd(match.hwnd, match.title)
        if not ok:
            return False, detail
        if detail == "already_foreground":
            return True, f"Window '{match.title}' is already in the foreground — do NOT call focus_window for it again."
        return True, f"Focused window '{match.title}' ({detail})."

    def refocus(self, title: str) -> str:
        """After a pause for the user: bring the task window back if another window is now in front."""
        if not title:
            return "there is no task window to return to"
        if sys.platform != "win32" or _foreground_title() == title:
            return "the task window is still in front"
        if any(a in title.lower() for a in self.exclude_apps):
            return "the task window is one the agent may not use"
        for w in list_open_windows():
            if w.title == title and not w.is_minimized:
                ok, detail = _focus_window_hwnd(w.hwnd, w.title)
                return f"brought the task window '{title[:40]}' back to the front" if ok else f"could not bring '{title[:40]}' back ({detail[:60]})"
        return f"the task window '{title[:40]}' is no longer open (or was minimized by the user)"

    @staticmethod
    def _close_windows(query: str, close_all: bool = False) -> Tuple[bool, str]:
        """Deterministically send WM_CLOSE ONLY to hwnd(s) matching query — never touches other windows."""
        if sys.platform != "win32":
            return True, f"[Stub] Closed window(s) matching {query}"
        matches = match_windows(query, list_open_windows())
        if not matches:
            return False, f"No open window matching '{query}'."
        targets = matches if close_all else matches[:1]
        user32 = ctypes.windll.user32
        closed_titles = []
        for w in targets:
            user32.PostMessageW(w.hwnd, WM_CLOSE, 0, 0)
            closed_titles.append(w.title)
        return True, f"Closed {len(closed_titles)} window(s): {', '.join(closed_titles)}."

    def _show_window_state(self, query: str, sw_cmd: int, verb: str) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return True, f"[Stub] {verb} {query}"
        query = (query or "").strip().strip('"')
        if sw_cmd == SW_MINIMIZE and query.lower() in {"all", "everything", "desktop"}:
            self._pyautogui.hotkey("win", "d")
            return True, "Minimized all windows (Win+D)."
        matches = match_windows(query, list_open_windows())
        if not matches:
            return False, f"No open window matching '{query}'."
        match = matches[0]
        ctypes.windll.user32.ShowWindow(match.hwnd, sw_cmd)
        return True, f"{verb} window '{match.title}'."

    @staticmethod
    def _send_mouse_drag_win32(x1: int, y1: int, x2: int, y2: int, duration: float = 0.35) -> bool:
        """Perform a real hardware-level Win32 SendInput mouse drag (works in WinUI 3 Paint & HTML5 Canvas)."""
        if not IS_WINDOWS:
            return False
        try:
            import ctypes

            user32 = ctypes.windll.user32
            vx = user32.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
            vy = user32.GetSystemMetrics(77)   # SM_YVIRTUALSCREEN
            vw = user32.GetSystemMetrics(78)   # SM_CXVIRTUALSCREEN
            vh = user32.GetSystemMetrics(79)   # SM_CYVIRTUALSCREEN
            if vw <= 1 or vh <= 1:
                vw = max(1, user32.GetSystemMetrics(0))
                vh = max(1, user32.GetSystemMetrics(1))
                vx, vy = 0, 0

            MOUSEEVENTF_MOVE = 0x0001
            MOUSEEVENTF_LEFTDOWN = 0x0002
            MOUSEEVENTF_LEFTUP = 0x0004
            MOUSEEVENTF_VIRTUALDESK = 0x4000
            MOUSEEVENTF_ABSOLUTE = 0x8000
            INPUT_MOUSE = 0

            class MOUSEINPUT(ctypes.Structure):
                _fields_ = [
                    ("dx", ctypes.c_long),
                    ("dy", ctypes.c_long),
                    ("mouseData", ctypes.c_ulong),
                    ("dwFlags", ctypes.c_ulong),
                    ("time", ctypes.c_ulong),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
                ]

            class _INPUT_UNION(ctypes.Union):
                _fields_ = [("mi", MOUSEINPUT)]

            class INPUT(ctypes.Structure):
                _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

            def _to_abs(px: int, py: int) -> tuple[int, int]:
                ax = int(round((px - vx) * 65535.0 / max(1, vw - 1)))
                ay = int(round((py - vy) * 65535.0 / max(1, vh - 1)))
                return max(0, min(65535, ax)), max(0, min(65535, ay))

            def _send(px: int, py: int, flags: int) -> None:
                ax, ay = _to_abs(px, py)
                inp = INPUT(
                    type=INPUT_MOUSE,
                    union=_INPUT_UNION(
                        mi=MOUSEINPUT(
                            dx=ax,
                            dy=ay,
                            mouseData=0,
                            dwFlags=flags | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                            time=0,
                            dwExtraInfo=None,
                        )
                    ),
                )
                user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

            # 1. Move to start & settle
            _send(x1, y1, MOUSEEVENTF_MOVE)
            time.sleep(0.05)
            # 2. Press left button
            _send(x1, y1, MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.06)
            # 3. Smooth interpolated pointer-move events while button is held
            steps = 28
            step_sleep = max(0.006, duration / steps)
            for i in range(1, steps + 1):
                t = i / float(steps)
                ix = int(round(x1 + (x2 - x1) * t))
                iy = int(round(y1 + (y2 - y1) * t))
                _send(ix, iy, MOUSEEVENTF_MOVE)
                time.sleep(step_sleep)
            # 4. Hold briefly at destination then release
            time.sleep(0.05)
            _send(x2, y2, MOUSEEVENTF_LEFTUP)
            return True
        except Exception as exc:
            logger.debug("Win32 SendInput drag failed, falling back to pyautogui: %s", exc)
            return False

    def _paste_unicode(self, text: str, sender: Optional[Any] = None) -> bool:
        """Thread-safe pure Win32 clipboard paste (zero Tkinter thread crashes) with full clipboard restore."""
        if sys.platform != "win32":
            self._pyautogui.write(text, interval=0.01)
            return True

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        user32.GetClipboardData.restype = ctypes.c_void_p
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p

        def _get_clip() -> Optional[str]:
            if not user32.OpenClipboard(None):
                return None
            try:
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if not handle:
                    return None
                ptr = kernel32.GlobalLock(handle)
                if not ptr:
                    return None
                try:
                    return ctypes.wstring_at(ptr)
                finally:
                    kernel32.GlobalUnlock(handle)
            finally:
                user32.CloseClipboard()

        def _set_clip(val: str) -> bool:
            raw = (val + "\x00").encode("utf-16-le")
            if not user32.OpenClipboard(None):
                return False
            try:
                user32.EmptyClipboard()
                hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw))
                if not hmem:
                    return False
                ptr = kernel32.GlobalLock(hmem)
                if not ptr:
                    return False
                try:
                    ctypes.memmove(ptr, raw, len(raw))
                finally:
                    kernel32.GlobalUnlock(hmem)
                user32.SetClipboardData(CF_UNICODETEXT, hmem)
                return True
            finally:
                user32.CloseClipboard()

        prev_clip = _get_clip()
        if _set_clip(text):
            time.sleep(0.04)
            if sender is not None:
                sender.hotkey(["ctrl", "v"])
            else:
                try:
                    import keyboard as _kb  # type: ignore

                    _kb.send("ctrl+v")
                except Exception:
                    self._pyautogui.hotkey("ctrl", "v")
            # Wait for WinUI 3 / Common Item Dialog to finish reading WM_PASTE before restoring clipboard
            time.sleep(0.16)
            if prev_clip is not None:
                _set_clip(prev_clip)
            return True
        if sender is None:
            self._pyautogui.write(text, interval=0.01)
        return False

    def copy_image_to_clipboard(self, image_path: str) -> Tuple[bool, str]:
        """Copy any local image file to the Windows clipboard as CF_DIB (works in Paint, Word, PPT, Discord, etc.)."""
        if sys.platform != "win32":
            return False, "Clipboard image copy requires Windows."
        from pathlib import Path as _Path

        p = _Path(image_path)
        if not p.exists() or not p.is_file():
            return False, f"Image not found: {image_path}"
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="BMP")
                dib = buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER -> CF_DIB payload
        except Exception as exc:
            return False, f"Failed to load image '{image_path}': {exc}"

        CF_DIB = 8
        GMEM_MOVEABLE = 0x0002
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p

        if not user32.OpenClipboard(None):
            return False, "Could not open Windows clipboard."
        try:
            user32.EmptyClipboard()
            hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(dib))
            if not hmem:
                return False, "GlobalAlloc failed for CF_DIB."
            ptr = kernel32.GlobalLock(hmem)
            if not ptr:
                return False, "GlobalLock failed for CF_DIB."
            try:
                ctypes.memmove(ptr, dib, len(dib))
            finally:
                kernel32.GlobalUnlock(hmem)
            if not user32.SetClipboardData(CF_DIB, hmem):
                return False, "SetClipboardData(CF_DIB) failed."
        finally:
            user32.CloseClipboard()
        return True, f"Copied '{p.name}' ({len(dib)} bytes CF_DIB) to clipboard."

    def paste_image_file(self, image_path: str) -> Tuple[bool, str]:
        """Copy an image file to clipboard (CF_DIB) and paste it onto the active canvas/window via Ctrl+V."""
        if self.dry_run:
            return True, f"[DRY RUN] Would copy and paste '{image_path}' onto active canvas."
        ok, msg = self.copy_image_to_clipboard(image_path)
        if not ok:
            return False, msg
        sender = getattr(self, "_input_sender", default_sender)
        sender.modifier_guard()
        time.sleep(0.05)
        sender.hotkey(["ctrl", "v"])
        time.sleep(0.18)
        return True, f"{msg} Pasted via Ctrl+V."

    @staticmethod
    def _check_reckless_close_click(
        decision: Decision,
        snapshot: ScreenSnapshot,
        cx: int,
        cy: int,
    ) -> Optional[str]:
        """Block accidental clicks on a top-level window's top-right Close/Fermer X button."""
        if "[USER_APPROVED_CLOSE]" in (decision.reason or ""):
            return None
        if getattr(snapshot, "modal_dialog_title", ""):
            return None
        el = snapshot.get_element(decision.target_element_id) if decision.target_element_id is not None else None
        if el is not None and is_titlebar_close_element(el, snapshot):
            return (
                f"BLOCKED_SAFETY: Refused to click top-right titlebar '{el.name}' button at ({cx},{cy}) — "
                "that closes the ENTIRE application window! To dismiss a webpage popup/overlay, press Escape "
                "or click a close icon INSIDE the page body (y > 80px)."
            )
        w = max(1, int(snapshot.width or 1920))
        lbl = (decision.target_label or "").strip().lower()
        is_close_lbl = any(k in lbl for k in ("fermer", "close", "quitter", "quit", "exit"))
        if is_close_lbl and cy <= 68 and cx >= int(w * 0.84):
            return (
                f"BLOCKED_SAFETY: Refused to click top-right titlebar close target '{decision.target_label}' "
                f"at ({cx},{cy}) — that closes the ENTIRE app! Press Escape or click inside the webpage (y > 80px)."
            )
        if cy <= 42 and cx >= (w - 55):
            return (
                f"BLOCKED_SAFETY: Refused raw click on extreme top-right window-close X corner ({cx},{cy})! "
                "To close a popup inside a site, press Escape or click below the browser titlebar (y > 80px)."
            )
        return None

    @staticmethod
    def _check_reckless_close_hotkey(decision: Decision, keys: List[str]) -> Optional[str]:
        """Block unapproved app-killing hotkeys (Alt+F4, Ctrl+Shift+W, Ctrl+Q)."""
        if "[USER_APPROVED_CLOSE]" in (decision.reason or ""):
            return None
        kset = set(keys)
        if kset in ({"alt", "f4"}, {"ctrl", "shift", "w"}, {"ctrl", "q"}):
            return (
                f"BLOCKED_SAFETY: Refused destructive app-closing hotkey '{'+'.join(keys)}'! "
                "Never close an entire application unless the user explicitly asked to close it."
            )
        return None

    def wait_until_settled(
        self,
        max_wait_s: float = 1.2,
        poll_s: float = 0.14,
        diff_threshold_pct: float = 0.35,
    ) -> Tuple[bool, str]:
        """Adaptive motion-settled / DOM-idle wait replacing hardcoded time.sleep() calls.

        Exits early (~140ms) when the screen is already still; waits up to `max_wait_s`
        while spinners, transitions, or browser navigations are actively updating.
        """
        if self.dry_run:
            return True, "[DRY RUN] Settled."
        t0 = time.monotonic()
        # If browser CDP is connected and active, ask DOM for quiet first (fast no-op if not Chromium)
        dom = getattr(self, "browser_dom", None)
        if dom is not None and getattr(dom, "is_available", lambda: False)():
            try:
                cur_snap, _ = self.capture_snapshot(False)
                if cur_snap.surface_kind in {"browser_dom", "browser_canvas"}:
                    ok_d, msg_d = dom.wait_for_settled(
                        window_title=cur_snap.window_title,
                        timeout_s=min(max_wait_s, 1.5),
                        quiet_ms=220,
                    )
                    if ok_d:
                        return True, msg_d
            except Exception:
                pass

        try:
            from visual_grounder import compute_visual_region_diff

            prev_snap, _ = self.capture_snapshot(False)
            prev_img = prev_snap.clean_jpeg_bytes or prev_snap.som_jpeg_bytes
            while (time.monotonic() - t0) < max_wait_s:
                time.sleep(max(0.05, poll_s))
                nxt_snap, _ = self.capture_snapshot(False)
                nxt_img = nxt_snap.clean_jpeg_bytes or nxt_snap.som_jpeg_bytes
                diff = compute_visual_region_diff(prev_img, nxt_img)
                if diff.changed_pct <= diff_threshold_pct:
                    return True, f"Screen settled in {int((time.monotonic() - t0) * 1000)}ms (diff={diff.changed_pct:.2f}%)."
                prev_img = nxt_img
            return True, f"Settle cap reached ({int((time.monotonic() - t0) * 1000)}ms)."
        except Exception as exc:
            return False, f"wait_until_settled fallback: {exc}"

    def invoke_uia_pattern(
        self,
        element_id: Optional[int],
        snapshot: ScreenSnapshot,
        pattern: str = "auto",
        value: Optional[str] = None,
        x_norm: Optional[int] = None,
        y_norm: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Execute a native Windows UIA Control Pattern (Invoke/SetValue/Toggle/Select/Expand/Collapse/Scroll) on an element."""
        if self.dry_run:
            return True, f"[DRY RUN] UIA pattern '{pattern}' on element={element_id}."
        cx = cy = None
        if element_id is not None:
            el = snapshot.get_element(element_id)
            if el is not None:
                if is_titlebar_close_element(el, snapshot):
                    return False, f"BLOCKED_SAFETY: Refused UIA pattern '{pattern}' on titlebar close button '{el.name}'."
                cx, cy = el.bbox.center
        if cx is None and x_norm is not None and y_norm is not None:
            cx, cy = snapshot.norm_to_screen_xy(x_norm, y_norm)
        if cx is None or cy is None:
            return False, "Missing element_id or coordinates for invoke_uia_pattern."
        return self._uia_worker.invoke_pattern(cx, cy, pattern=pattern, value=value)
