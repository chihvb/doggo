"""How the dog moves: where he is, what he is doing, and what he does next. No windows are opened here.

avatar_overlay.py draws what this says, 25 times a second. The owner can ask for anything in ACTIONS by voice, by typing or in
the right-click menu; when nobody asks, he amuses himself. What was asked for wins over that, and work wins over tricks:
while a task runs he only changes place, size and visibility.
"""

from __future__ import annotations

import ctypes
import math
import random
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

STATE_TO_SPRITE: Dict[str, str] = {
    "idle": "idle", "ptt_idle": "idle", "muted": "idle", "listening": "listening", "recording": "listening", "thinking": "thinking",
    "learning": "thinking", "acting": "acting", "speaking": "speaking", "done": "done", "happy": "done", "confirm": "done",
    "sit": "sit", "laydown": "laydown", "sleep": "sleep", "silly": "silly", "throw": "throw", "catch": "catch",
}
IDLE = {"idle", "ptt_idle"}
QUIET = IDLE | {"listening", "speaking", "muted", "done", "happy"}  # nothing is being done on the PC: tricks are fine
TRAVEL = {"walk", "run", "leap"}
LASTING = {"sit", "laydown", "sleep", "follow"}  # until told otherwise, when the owner asked
SAID = {"laydown": "Lying down.", "sleep": "Good night.", "fetch": "Fetch!", "silly": "Bleh!", "dance": "Watch this.", "jump": "Hop!",
        "cheer": "Thank you!", "walk": "Off for a walk.", "run": "Running!", "sit": "Sitting."}
_LYING = {"laydown", "sleep"}
SIZES = (0.6, 0.8, 1.0, 1.25, 1.5)
SIZE_NAMES = {0.6: "tiny", 0.8: "small", 1.0: "normal", 1.25: "big", 1.5: "huge"}
TRICKS = ("sit", "laydown", "sleep", "fetch", "silly", "dance", "jump", "cheer", "walk", "run")
ACTIONS = ("go", "come", "follow", "stay", "wander", "aside", *TRICKS, "trick", "wake", "bigger", "smaller", "normal_size", "hide", "show")
WHILE_WORKING = {"go", "come", "stay", "aside", "bigger", "smaller", "normal_size", "hide", "show"}
PLACES = ("top left", "top", "top right", "left", "middle", "right", "bottom left", "bottom", "bottom right", "other side")
TASKBAR = 46
BALL = 28
_WORK_NOTE = "I'm working right now. Ask me again when I'm done."


# --- windows he can sit on ---------------------------------------------------------------------------
@dataclass
class Win:
    hwnd: int
    title: str
    app: str  # program name without .exe
    left: int
    top: int
    right: int
    bottom: int
    minimized: bool = False
    seen: Tuple[int, ...] = ()  # x positions where its top edge is not covered by another window


_OWN = {"Program Manager", "Windows Input Experience", "WinLiveDogAvatarOverlay", "WinLiveTennisBall", "WinLiveTextChat", "DoggoScreenHUD"}
_ALIASES = {
    "browser": ("chrome", "msedge", "firefox", "brave", "opera"), "navigateur": ("chrome", "msedge", "firefox", "brave", "opera"),
    "edge": ("msedge",), "file explorer": ("explorer",), "files": ("explorer",), "explorateur": ("explorer",), "paint": ("mspaint",),
    "word": ("winword",), "calculator": ("calculatorapp", "calc"), "calculatrice": ("calculatorapp", "calc"), "bloc notes": ("notepad",),
    "vs code": ("code",), "terminal": ("windowsterminal", "cmd", "powershell"),
}


def _program_of(hwnd: int) -> str:
    k32, pid = ctypes.windll.kernel32, wintypes.DWORD(0)
    ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    k32.OpenProcess.restype = wintypes.HANDLE
    handle = k32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf, size = ctypes.create_unicode_buffer(520), wintypes.DWORD(520)
        if not k32.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, buf, ctypes.byref(size)):
            return ""
        return buf.value.rsplit("\\", 1)[-1].rsplit(".", 1)[0].lower()
    finally:
        k32.CloseHandle(wintypes.HANDLE(handle))


def open_windows() -> List[Win]:
    """The user's windows, front to back."""
    if sys.platform != "win32":
        return []
    user32, dwm = ctypes.windll.user32, getattr(ctypes.windll, "dwmapi", None)
    user32.WindowFromPoint.argtypes, user32.WindowFromPoint.restype = [wintypes.POINT], wintypes.HWND
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [wintypes.HWND, wintypes.UINT], wintypes.HWND
    found: List[Win] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd: int, _l: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        cloaked = ctypes.c_int(0)
        if dwm is not None and dwm.DwmGetWindowAttribute(wintypes.HWND(hwnd), 14, ctypes.byref(cloaked), 4) == 0 and cloaked.value:
            return True
        buf = ctypes.create_unicode_buffer(300)
        user32.InternalGetWindowText(hwnd, buf, 300)  # GetWindowText waits for the window's program, for ever if it is busy
        title = buf.value.strip()
        r = wintypes.RECT()
        if not title or title in _OWN or not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return True
        small = bool(user32.IsIconic(hwnd))
        if small or (r.right - r.left >= 200 and r.bottom - r.top >= 120):
            found.append(Win(int(hwnd), title, _program_of(hwnd), r.left, r.top, r.right, r.bottom, small))
        return True

    try:
        user32.EnumWindows(visit, 0)
        for w in found:
            if not w.minimized:
                xs = [w.left + (w.right - w.left) * i // 10 for i in range(1, 10)]
                w.seen = tuple(x for x in xs if int(user32.GetAncestor(user32.WindowFromPoint(wintypes.POINT(x, w.top + 12)), 2) or 0) == w.hwnd)
    except Exception:  # noqa: BLE001 - only for fun: never worth a crash
        return []
    return found


def window_edge(hwnd: int) -> Optional[Tuple[int, int, int]]:
    """(left, top, right) now, or None when the window is closed or minimised."""
    if sys.platform != "win32" or not hwnd:
        return None
    user32, r = ctypes.windll.user32, wintypes.RECT()
    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd) or not user32.GetWindowRect(hwnd, ctypes.byref(r)):
        return None
    return int(r.left), int(r.top), int(r.right)


def cursor_position() -> Optional[Tuple[int, int]]:
    """Read only: nothing here ever moves the mouse."""
    if sys.platform != "win32":
        return None
    p = wintypes.POINT()
    return (int(p.x), int(p.y)) if ctypes.windll.user32.GetCursorPos(ctypes.byref(p)) else None


def find_window(name: str, windows: Sequence[Win]) -> Optional[Win]:
    """The window the owner means: by program, then by title; the frontmost one, and an open one before a minimised one."""
    want = " ".join(re.sub(r"[^\w ]+", " ", name.lower()).split())
    if not want:
        return next((w for w in windows if not w.minimized), None)
    apps = _ALIASES.get(want, (want.replace(" ", ""),))
    for test in (lambda w: w.app in apps, lambda w: re.search(rf"\b{re.escape(want)}\b", w.title.lower()),
                 lambda w: all(p in w.title.lower() for p in want.split())):
        hits = [w for w in windows if test(w)]
        if hits:
            return next((w for w in hits if not w.minimized), hits[0])
    return None


# --- sizes and places --------------------------------------------------------------------------------
@dataclass
class Geometry:
    """The overlay window at one size. The dog stands in the middle, so that his bubble fits on either side."""

    screen_w: int
    screen_h: int
    scale: float = 1.0
    sprite_w: int = 212

    BUBBLE = 322

    @property
    def sprite_h(self) -> int:
        return int(round(196 * self.scale))

    @property
    def gap(self) -> int:
        """From his middle to the bubble. The buttons above his head keep their width when he is small."""
        return max(self.sprite_w // 2 + 18, 122)

    @property
    def win_w(self) -> int:
        return 2 * (self.BUBBLE + 2 + self.gap)

    @property
    def win_h(self) -> int:
        return max(272, self.sprite_h + 74)

    @property
    def dog_cx(self) -> int:
        return self.win_w // 2

    @property
    def dog_cy(self) -> int:
        return self.win_h - self.sprite_h // 2 - 6

    @property
    def pill_dy(self) -> int:
        """How far the buttons above his head move down when he is small."""
        return self.win_h - self.sprite_h - 74

    @property
    def dangle(self) -> int:
        return int(44 * self.scale)  # his feet hang over the edge he sits on

    @property
    def min_x(self) -> int:
        return int(max(self.sprite_w * 0.42, 114)) - self.dog_cx

    @property
    def max_x(self) -> int:
        return max(self.min_x, self.screen_w - max(self.sprite_w // 2 + 14, 118) - self.dog_cx)

    @property
    def ground_y(self) -> int:
        return max(12, self.screen_h - self.win_h - TASKBAR)

    @property
    def top_y(self) -> int:
        return 4 - self.pill_dy

    def spot(self, place: str) -> Tuple[float, float]:
        x = self.min_x if "left" in place else self.max_x if "right" in place else self.screen_w // 2 - self.dog_cx
        y = self.top_y if "top" in place else self.ground_y if "bottom" in place or place in {"left", "right"} else (self.top_y + self.ground_y) // 2
        return float(x), float(y)


class DogBody:
    """What he does, one small step per tick. `sprite`, `x`, `y`, `ball` and `zzz` are what the overlay draws."""

    def __init__(self, geo: Geometry, sprites: Set[str], windows: Callable[[], List[Win]] = open_windows,
                 edge: Callable[[int], Optional[Tuple[int, int, int]]] = window_edge,
                 cursor: Callable[[], Optional[Tuple[int, int]]] = cursor_position, rng: Any = random, wander: bool = True, home: str = "") -> None:
        self.geo, self.sprites, self._windows, self._edge, self._cursor, self.rng = geo, sprites, windows, edge, cursor, rng
        self.mode, self.action, self.asked = "idle", "stand", False
        self.wander = wander  # amuses himself between tasks
        self.wander_asked = False  # was told to: then also while he listens
        self.hidden = False
        self.scale = geo.scale
        self.home: Optional[Tuple[float, float]] = None  # where he was told to be; he stays there, also during tasks
        self.home_name = ""
        self._hide_at = 0.0
        self.now = 0.0
        self.until = 1.8
        self.x, self.y = geo.spot("bottom right")
        if home in PLACES and home != "other side":
            self.home, self.home_name = geo.spot(home), home
            self.x, self.y = self.home
        self.sprite = "idle"
        self.dir = -1
        self.bounce = self.phase = self.bob = 0.0
        self.vy = self._t = self._speed = self._frame_t = 0.0
        self._frame = 0
        self._from = self._to = (self.x, self.y)
        self._base = self.y
        self.seat, self.seat_dx, self.seat_name = 0, 0, ""
        self.ball: Optional[List[float]] = None  # x, y, vx, vy
        self.zzz: Optional[float] = None
        self.next: List[Tuple[str, str, str]] = []  # asked for, to be done after this
        self.late = ""  # something asked for earlier did not work out; the overlay says it
        self._asked_at = -1e9
        self._pose()

    # --- what the overlay tells him ---
    def resize(self, geo: Geometry, sprites: Set[str]) -> None:
        """Same spot on the screen at another size: his feet stay where they are."""
        old, centre = self.geo, self.x + self.geo.dog_cx
        feet = self.y + old.win_h
        grounded = self.on_ground
        self.geo, self.sprites = geo, sprites
        self.x = min(max(centre - geo.dog_cx, geo.min_x), geo.max_x)
        self.y = float(geo.ground_y) if grounded else max(float(geo.top_y), feet - geo.win_h)
        if self.home is not None:
            self.home = geo.spot(self.home_name) if self.home_name in PLACES else (self.x, self.y)
        if self.action in TRAVEL and self.home is not None:
            self.x, self.y = self.home
        if self.action not in LASTING:
            self._finish()

    def set_mode(self, mode: str) -> None:
        self.mode = mode or "idle"
        if self.mode not in QUIET:
            self.next.clear()
            if self.action not in {"stand", "fall"} and not self.travelling:
                self._rest()
        if self.mode == "confirm":  # the buttons must hold still
            self.x, self.y = self.home if self.home is not None else (self.x, float(self.geo.ground_y))
            self._rest()

    def calm(self) -> None:
        """The owner said stop: he stops playing too."""
        self.next.clear()
        if self.action not in {"stand", "fall"}:
            self._rest()
            self.until = self.now + 6.0

    def heard_himself(self) -> None:
        """He is about to say something."""
        if self.action == "sleep" and not (self.asked and self.now - self._asked_at < 10):  # "good night" may follow "go to sleep"
            self._rest()
        elif not self.asked and self.action not in {"stand", "sit", "fall"}:
            self._rest()
        self.until = max(self.until, self.now + 1.0)

    def show(self) -> None:
        self.hidden, self._hide_at = False, 0.0

    def picked_up(self) -> None:
        self.next.clear()
        self._rest()
        self.action = "stand"

    def dropped(self) -> None:
        """The owner dragged him somewhere and let go."""
        self.next.clear()
        self.x = min(max(self.x, self.geo.min_x), self.geo.max_x)
        if self.home is not None:
            self.home, self.home_name = (self.x, float(self.geo.ground_y)), "here"
        self._rest()
        self.until = self.now + 3.0

    @property
    def travelling(self) -> bool:
        """On his way to where he was told to be."""
        return self.asked and self.home is not None and self.action in TRAVEL

    # --- what the owner asks for ---
    def ask(self, action: str, place: str = "", window: str = "", after: bool = False) -> Tuple[bool, str]:
        """(done, what to say about it). `after`: part of one request, so it comes after what he is doing for it."""
        if action not in ACTIONS:
            return False, f"I don't know how to do '{action}'. I can: {', '.join(ACTIONS)}."
        if self.mode not in QUIET and action not in WHILE_WORKING:
            return False, _WORK_NOTE
        on_the_way = self.travelling or (self.asked and self.seat and self.action == "leap")
        if on_the_way and action == "stay" and not self.next:
            return True, "I'll stay there."  # "go to the corner and stay": not halfway
        if (after and (self.asked or self.next)) or (on_the_way and action in TRICKS and action != "sit"):  # "go to the top left and dance"
            self.next.append((action, place, window))
            if self.action in LASTING and self.until == math.inf:
                self.until = self.now + 4.0
            return True, SAID.get(action, "Then I'll do that.")
        self.next.clear()
        return self._do(action, place, window)

    def _do(self, action: str, place: str = "", window: str = "", asked: bool = True) -> Tuple[bool, str]:
        if asked:
            self.hidden, self._hide_at = self.hidden and action == "hide", 0.0
        if action == "trick":
            action = self.rng.choice(["dance", "silly", "fetch", "jump"])
        if action in {"bigger", "smaller", "normal_size"}:
            return self._size(action)
        if action == "hide":
            if self.action in TRAVEL and not self.travelling:
                self._rest()
            self._hide_at = self.now + 2.5  # time to read what he says about it
            return True, "I'm hiding. Say 'come back' or press F7 when you want me."
        if action == "show":
            return True, "Here I am."
        self._asked_at = self.now
        self.ball = self.zzz = None
        if action == "stay":
            return self._stay()
        if action == "wander":
            self.home, self.home_name, self.wander, self.wander_asked, self.asked = None, "", True, True, False
            self._rest()
            self.until = self.now
            return True, "I'll have a look around."
        if action in {"go", "aside", "come"}:
            return self._go(action, place)
        if action == "follow":
            if self._cursor() is None or not self._can("run_1_r"):
                return False, "I can't follow the mouse here."
            self.home, self.home_name, self.seat = None, "", 0
            self._begin("follow", asked)
            return True, "Following your mouse. Say 'stay' to stop me."
        if action == "wake":
            self._rest()
            self.until = self.now + 6.0
            return True, "OK."
        return self._trick(action, window, asked)

    def _size(self, action: str) -> Tuple[bool, str]:
        i = min(range(len(SIZES)), key=lambda n: abs(SIZES[n] - self.scale))
        new = SIZES.index(1.0) if action == "normal_size" else i + (1 if action == "bigger" else -1)
        if not 0 <= new < len(SIZES):
            return False, f"That's as {'big' if action == 'bigger' else 'small'} as I get."
        self.scale = SIZES[new]
        return True, f"I'm {SIZE_NAMES[self.scale]} now."

    def _stay(self) -> Tuple[bool, str]:
        self.wander_asked = False
        if self.action == "sit" and self.seat:
            self.asked, self.until = True, math.inf
            return True, f"I'll stay on {self.seat_name}."
        self.home, self.home_name = (self.x, self.y), "here"
        if self.action in {"sit", "laydown", "sleep"}:
            self.asked, self.until = True, math.inf
        else:
            self.asked = False
            self._rest()
        return True, "I'll stay here."

    def _go(self, action: str, place: str) -> Tuple[bool, str]:
        g = self.geo
        here = self.x + g.dog_cx
        if action == "come":
            at = self._cursor()
            if at is None:
                return False, "I can't see your mouse."
            side = -1 if at[0] > g.screen_w / 2 else 1  # beside the pointer, never on it
            x = min(max(at[0] + side * (g.sprite_w * 0.5 + 30) - g.dog_cx, g.min_x), g.max_x)
            y = min(max(float(at[1] - g.dog_cy), float(g.top_y)), float(g.ground_y))
            to, name, said = (float(x), float(g.ground_y) if g.ground_y - y < 120 else y), "here", "Coming."
        else:
            if action == "aside":
                at = self._cursor()
                centre = at[0] if at is not None else here
                place = "bottom left" if centre > g.screen_w / 2 else "bottom right"
            if place == "other side":
                row = "bottom" if self.on_ground else "top" if self.y < g.screen_h * 0.25 else ""
                place = f"{row} {'left' if here > g.screen_w / 2 else 'right'}".strip()
            if place not in PLACES:
                return False, f"I don't know where '{place}' is. I know: {', '.join(PLACES)}."
            to, name = g.spot(place), place
            said = "Out of your way." if action == "aside" else f"Going to the {place}."
        self.home, self.home_name, self.seat = to, name, 0
        if math.dist(to, (self.x, self.y)) < 8:
            self._rest()
            return True, "I'm already there."
        self._travel(to)
        return True, said

    def _trick(self, act: str, window: str, asked: bool) -> Tuple[bool, str]:
        if act == "sit":
            return self._sit(window, asked)
        need = {"fetch": "throw_r", "walk": "walk_1_r", "run": "run_1_r", "dance": "silly", "jump": "idle", "cheer": "done"}.get(act, act)
        if not self._can(need):
            return False, "I don't have a picture for that."
        if act in {"fetch", "walk", "run"}:
            self.home, self.home_name = None, ""  # a run-around ends his stay
        lying_on_window = self.seat and act in _LYING and self.action in {"sit", *_LYING}
        if act in {"fetch", "walk", "run", *_LYING} and not self.on_ground and self.home is None and not lying_on_window:  # come down first
            self.seat, self.vy = 0, 0.0
            self.next.insert(0, (act, "", ""))
            self._begin("fall", asked)
            return True, SAID[act]
        if act in _LYING and not lying_on_window:
            self.seat = 0
        self._begin(act, asked)
        r = self.rng.uniform
        if act in _LYING:
            self.until = math.inf if asked else self.now + r(6.0, 14.0)
            self.zzz = 0.0 if act == "sleep" else None
            self.sprite = act
        elif act in {"silly", "dance", "cheer"}:
            self.until = self.now + {"silly": r(2.6, 4.4), "dance": 4.6, "cheer": 2.6}[act]
            self.sprite, self.bounce = "silly" if act != "cheer" else "done", 1.0
        elif act == "jump":
            self.vy, self._base = -17.0, self.y
        elif act == "fetch":
            self.dir = 1 if self.x + self.geo.dog_cx < self.geo.screen_w * 0.5 else -1
            self.until, self.bounce = self.now + 0.42, 0.7
            self.sprite = self._side("throw")
        else:  # walk, run: to some other spot along the bottom
            to = max((self.rng.randint(self.geo.min_x, self.geo.max_x) for _ in range(5)), key=lambda x: abs(x - self.x))
            self._to, self._speed = (float(to), float(self.geo.ground_y)), (11.0 if asked else 6.2) if act == "run" else 2.7
        return True, SAID[act]

    def _sit(self, window: str, asked: bool) -> Tuple[bool, str]:
        g = self.geo
        window = "window" if window.strip().lower() in {"window", "any window", "this", "it"} else window.strip()
        room = g.sprite_h - g.dangle  # above the window, for him
        spots = [(w, x) for w in self._windows() if not w.minimized and room <= w.top <= g.screen_h - 160
                 for x in [x for x in w.seen if 60 <= x <= g.screen_w - 60]]
        pick = None
        if window == "window":  # any: the frontmost with room on top
            if not spots:
                return False, "None of your windows has room above it for me. Make one smaller and I'll sit on it."
            pick = spots[0][0], self.rng.choice([x for w, x in spots if w is spots[0][0]])
        elif window:
            w = find_window(window, self._windows())
            name = window[:1].upper() + window[1:]
            if w is None:
                return False, f"I can't see a window called '{window}'."
            if w.minimized:
                return False, f"{name} is minimised, so I can't sit on it."
            if w.top < room:
                return False, f"{name} reaches the top of the screen, so there's no room for me on it."
            mine = [x for v, x in spots if v.hwnd == w.hwnd]
            if not mine:
                return False, f"{name} is behind other windows, so I can't sit on it."
            pick = (w, self.rng.choice(mine))
        elif spots and not asked:
            pick = self.rng.choice(spots)
        if not self._can("sit"):
            return False, "I don't have a picture for that."
        if pick is None:  # plain "sit": right where he is
            self.seat = 0
            if not self.on_ground and self.home is None:
                self.y = float(g.ground_y)
            self._begin("sit", asked)
            self.until = math.inf if asked else self.now + self.rng.uniform(6.0, 10.0)
            self.sprite = "sit"
            return True, "Sitting."
        w, x = pick
        self.home, self.home_name = None, ""
        self.seat, self.seat_dx, self.seat_name = w.hwnd, x - w.left, w.title[:40] if window in {"", "window"} else window
        self._begin("leap", asked)
        self._leap_to(self._on_edge((w.left, w.top, w.right)))
        return True, f"Sitting on {'that window' if window in {'', 'window'} else window}."

    # --- small helpers ---
    @property
    def on_ground(self) -> bool:
        return self.y >= self.geo.ground_y - 4

    def _can(self, sprite: str) -> bool:
        return sprite in self.sprites

    def _side(self, name: str) -> str:
        return f"{name}_{'r' if self.dir > 0 else 'l'}"

    def _begin(self, action: str, asked: bool) -> None:
        self.action, self.asked, self.until, self._t = action, asked, math.inf, 0.0
        self.ball = self.zzz = None

    def _pose(self, talking: bool = False, bounce: bool = False) -> None:
        """How he stands around in this mode. High up he sits, as on a ledge."""
        key = STATE_TO_SPRITE.get(self.mode, "idle")
        if self.mode in IDLE | {"listening", "muted"}:
            if self.home is not None and not self.on_ground and self._can("sit"):
                key = "sit"
            elif talking:
                key = "speaking"
        if bounce and key != self.sprite:
            self.bounce = 1.0
        self.sprite = key

    def _rest(self) -> None:
        """End what he is doing. In the air with nothing under him he comes down."""
        self.ball = self.zzz = None
        self.seat = 0
        self.action, self.asked = "stand", False
        self.until = self.now + self.rng.uniform(2.0, 4.5)
        if not self.on_ground and self.home is None:
            self.action, self.vy = "fall", 0.0
        self._pose()

    def _finish(self) -> None:
        """This is done; on to the next thing he was asked for."""
        up_there = bool(self.seat and self.action in {"sit", *_LYING} and self.next and self.next[0][0] in _LYING)  # a nap on the window
        if not up_there:
            self._rest()
        while self.next and (self.action == "stand" or up_there):
            up_there = False
            ok, said = self._do(*self.next.pop(0))
            if not ok:
                self.late = said
            if self.next and self.action in LASTING:
                self.until = self.now + 4.0

    def _travel(self, to: Tuple[float, float]) -> None:
        if self.on_ground and to[1] >= self.geo.ground_y - 4 and self._can("run_1_r"):
            far = abs(to[0] - self.x)
            self._begin("run" if far > 350 else "walk", True)
            self._to, self._speed = to, min(26.0, max(12.0, far / 60)) if far > 350 else 6.0  # there in about three seconds
        else:
            self._begin("leap", True)
            self._leap_to(to)

    def _leap_to(self, to: Tuple[float, float]) -> None:
        self._from, self._to, self._t = (self.x, self.y), to, 0.0
        self._speed = min(0.06, max(0.022, 30.0 / max(1.0, math.dist(self._from, to))))
        self.dir = 1 if to[0] >= self.x else -1
        self.sprite = self._side("run_1") if self._can("run_1_r") else "idle"

    def _on_edge(self, edge: Tuple[int, int, int]) -> Tuple[float, float]:
        left, top, right = edge
        x = max(left + 40, min(right - 40, left + self.seat_dx))
        return float(min(max(x - self.geo.dog_cx, self.geo.min_x), self.geo.max_x)), float(top - self.geo.win_h + (12 * self.geo.scale if self.action in _LYING else self.geo.dangle))

    def _step(self, to_x: float, speed: float, gait: str) -> float:
        """One stride along the ground; returns how far it still is."""
        dx = to_x - self.x
        if abs(dx) <= speed + 2:
            self.x = to_x
            return 0.0
        self.dir = 1 if dx > 0 else -1
        self.x = min(max(self.x + self.dir * speed, self.geo.min_x), self.geo.max_x)
        self._frame_t += 0.04
        if self._frame_t >= (0.24 if gait == "walk" else 0.12):
            self._frame_t, self._frame = 0.0, 1 - self._frame
        self.sprite = self._side(f"{gait}_{self._frame + 1}")
        self.bob = -abs(math.sin(self.phase * (2.1 if gait == "walk" else 3.4))) * (2.5 if gait == "walk" else 6.5)
        return abs(to_x - self.x)

    # --- time ---
    def tick(self, now: float, bubble: bool = False, chat: bool = False, dragging: bool = False) -> None:
        """`bubble`: he is saying something; `chat`: the text box beside him is open."""
        self.now = now
        self.phase += 0.14 if self.mode in {"acting", "speaking"} else 0.06
        self.bob = math.sin(self.phase * 0.7) * 1.4 if self.action in {"sleep", "laydown"} else math.sin(self.phase) * (
            2.2 if self.mode in {"speaking", "acting"} else 1.2)
        self.bounce = self.bounce * 0.80 if self.bounce > 0.02 else 0.0
        if self._hide_at and now >= self._hide_at:
            self.hidden, self._hide_at = True, 0.0
        if dragging or ((chat or self.hidden) and self.action != "fall"):
            return
        playful = not bubble and (self.mode in IDLE or (self.wander_asked and self.mode in QUIET))
        if self.action == "stand":
            self._pose(talking=bubble, bounce=True)
            if playful and self.wander and self.sprites and now >= self.until:
                self._amuse()
            return
        if not self.asked and not playful and self.action not in {"fall", "sit"}:
            self._rest()
            return
        getattr(self, f"_do_{self.action}")()

    def _amuse(self) -> None:
        pool = [("laydown", 16), ("sleep", 12), ("silly", 14)]
        if self.home is None:
            pool += [("walk", 20), ("run", 12), ("sit", 20), ("fetch", 16)]
        elif not self.on_ground:
            pool = [("silly", 1)]
        ok, _ = self._do(self.rng.choice([k for k, w in pool for _ in range(w)]), asked=False)
        if not ok:
            self._rest()

    def _wait_out(self) -> None:
        if self.now >= self.until:
            self._finish()

    _do_silly = _do_cheer = _wait_out

    def _do_sit(self) -> None:
        if self.seat:
            edge = self._edge(self.seat)
            if edge is None:  # closed or minimised under him
                self._finish()
                return
            self.x, self.y = self._on_edge(edge)
        self._wait_out()

    _do_laydown = _do_sit

    def _do_sleep(self) -> None:
        self.zzz = (self.zzz or 0.0) + 0.055
        self._do_sit()

    def _do_dance(self) -> None:
        self._t += 0.04
        moves = ["run_1_r", "silly", "run_1_l", "done"]
        step = moves[int(self._t / 0.3) % 4]
        if step != self.sprite and self._can(step):
            self.sprite, self.bounce = step, 0.9
        self._wait_out()

    def _do_jump(self) -> None:
        self.vy += 1.65
        self.y += self.vy
        if self.y >= self._base and self.vy > 0:
            self.y, self.bounce = self._base, 1.0
            self._finish()

    def _do_walk(self) -> None:
        if self._step(self._to[0], self._speed, self.action) == 0:
            self._finish()

    _do_run = _do_walk

    def _do_leap(self) -> None:
        self._t = min(1.0, self._t + self._speed)
        if self.seat:  # the window may be moving
            edge = self._edge(self.seat)
            if edge is None:
                self._finish()
                return
            self._to = self._on_edge(edge)
        (sx, sy), (ex, ey), t = self._from, self._to, self._t
        self.x, self.y = sx + (ex - sx) * t, sy + (ey - sy) * t - math.sin(t * math.pi) * 95.0
        if t >= 1.0:
            self.x, self.y, self.bounce = ex, ey, 0.8
            if self.seat:
                self.action, self.sprite = "sit", "sit"
                self.until = self.now + (0.6 if self.next else math.inf if self.asked else self.rng.uniform(7.0, 14.0))
            else:
                self._finish()

    def _do_fall(self) -> None:
        self.vy += 1.65
        self.y += self.vy
        if self.y >= self.geo.ground_y:
            self.y, self.vy, self.bounce = float(self.geo.ground_y), 0.0, 1.0
            self._finish()

    def _do_follow(self) -> None:
        if self.now >= self.until:
            self._finish()
            return
        if not self.on_ground:
            self.vy = min(self.vy + 1.65, 26.0)
            self.y = min(self.y + self.vy, float(self.geo.ground_y))
            return
        self.vy = 0.0
        at = self._cursor()
        if at is None:
            return
        gap = at[0] - (self.x + self.geo.dog_cx)
        if abs(gap) <= self.geo.sprite_w * 0.6 + 20:
            self._pose()
            return
        to = min(max(at[0] - math.copysign(self.geo.sprite_w * 0.6, gap) - self.geo.dog_cx, self.geo.min_x), self.geo.max_x)
        far = abs(to - self.x)
        if self._step(to, 22.0 if far > 500 else 11.0 if far > 140 else 4.0, "run" if far > 140 else "walk") == 0:
            self._pose()

    def _do_fetch(self) -> None:
        g = self.geo
        if self.ball is None:
            if self.now < self.until:
                return
            if self._t:  # caught: enjoy it for a moment
                self._begin("silly" if self._can("silly") else "cheer", self.asked)
                self.sprite, self.bounce, self.until = "silly" if self.action == "silly" else "done", 1.0, self.now + 1.8
                return
            self.ball = [self.x + g.dog_cx + self.dir * 68, self.y + g.dog_cy - 32, self.dir * self.rng.uniform(11.5, 16.5), self.rng.uniform(-16.0, -11.0)]
            self.until = self.now + 6.5
            return
        b, floor = self.ball, g.screen_h - 68
        b[3] += 0.95
        b[0] += b[2]
        b[1] += b[3]
        if not 18 <= b[0] <= g.screen_w - BALL - 18:
            b[0], b[2] = min(max(b[0], 18.0), float(g.screen_w - BALL - 18)), -b[2] * 0.72
        if b[1] >= floor:
            b[1], b[2], b[3] = float(floor), b[2] * 0.92, -abs(b[3]) * 0.62
        dx = b[0] - (self.x + g.dog_cx)
        if abs(dx) < 58 and b[1] > g.screen_h - 210:
            self.dir = 1 if dx >= 0 else -1
            self.ball, self.sprite, self.bounce = None, self._side("catch"), 1.0
            self.until, self._t = self.now + 1.15, 1.0
        elif self.now >= self.until:
            self._finish()
        else:
            self._step(b[0] - g.dog_cx, 8.4, "run")

    # --- what he says about himself ---
    def status(self) -> Dict[str, Any]:
        g = self.geo
        cx, cy = self.x + g.dog_cx, self.y + g.dog_cy
        col = "left" if cx < g.screen_w / 3 else "right" if cx > g.screen_w * 2 / 3 else ""
        row = "bottom" if self.on_ground else "top" if cy < g.screen_h / 3 else "middle"
        on = f" on {self.seat_name}" if self.seat else ""
        doing = {"stand": "sitting" if self.sprite == "sit" else "standing", "sit": "sitting" + on, "laydown": "lying down" + on, "sleep": "sleeping" + on,
                 "follow": "following the mouse", "walk": "walking", "run": "running", "leap": "jumping somewhere", "fall": "coming down",
                 "fetch": "playing fetch", "silly": "being silly", "dance": "dancing", "jump": "jumping", "cheer": "being happy"}[self.action]
        return {"visible": not self.hidden, "doing": doing, "place": f"{row} {col}".strip() if row != "middle" or not col else col,
                "size": SIZE_NAMES.get(self.scale, "normal"), "told_to_stay": self.home is not None, "walks_around_between_tasks": self.wander and self.home is None}


__all__ = ["ACTIONS", "PLACES", "SIZES", "STATE_TO_SPRITE", "DogBody", "Geometry", "Win", "find_window", "open_windows"]
