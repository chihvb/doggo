"""The dog on the screen: a small always-on-top window that never takes the keyboard focus.

dog_body.py decides what he does and where he is; this file draws it, shows his speech bubble, the buttons above his head, the
text box (F7) and the right-click menu. It runs on its own thread: the public methods of FloatingAvatarOverlay only post
messages to it, and `ask` waits a moment for the answer.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import math
import queue
import random
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import app_link
from dog_body import BALL, IDLE, PLACES, SIZES, STATE_TO_SPRITE, DogBody, Geometry

logger = logging.getLogger(__name__)

TRANSPARENT_KEY = "#010203"
TRANSPARENT_RGB = (1, 2, 3)
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020  # clicks go through to the window behind
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

SPRITE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "assets" / "dog_avatar"
_STILL = ("idle", "listening", "thinking", "acting", "speaking", "done", "sit", "laydown", "sleep", "silly")
_MOVING = ("walk_1", "walk_2", "run_1", "run_2", "throw", "catch")  # drawn facing right, mirrored for left

BUBBLE_AUTO_HIDE_SEC = 6.5
BUBBLE_CHARS = 230
TICK_MS = 40


def resolve_sprite_path(state: str, sprite_dir: Path = SPRITE_DIR) -> Optional[Path]:
    """Return the PNG path for the given agent state, or None if sprites aren't installed."""
    key = STATE_TO_SPRITE.get((state or "idle").strip().lower(), "idle")
    cand = sprite_dir / f"{key}.png"
    if cand.exists():
        return cand
    fallback = sprite_dir / "idle.png"
    return fallback if fallback.exists() else None


def _prepare_chroma_pil_image(png_path: Path, height: int = 196):
    """Load an RGBA sprite PNG and snap transparent pixels to TRANSPARENT_RGB for crisp Win32 keying."""
    import numpy as np
    from PIL import Image

    im = Image.open(png_path).convert("RGBA")
    scale = height / max(1.0, float(im.height))
    im = im.resize((max(1, int(round(im.width * scale))), height), Image.Resampling.LANCZOS)
    arr = np.asarray(im)
    opaque = arr[..., 3] >= 115
    out = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    out[opaque] = arr[opaque, :3]
    out[~opaque] = TRANSPARENT_RGB
    out[opaque & (out == TRANSPARENT_RGB).all(axis=-1)] = (4, 5, 6)
    return Image.fromarray(out, mode="RGB")


def _foreground() -> int:
    if sys.platform != "win32":
        return 0
    ctypes.windll.user32.GetForegroundWindow.restype = wintypes.HWND
    return int(ctypes.windll.user32.GetForegroundWindow() or 0)


def _hwnd_of(win: Any) -> int:
    win.update_idletasks()
    return int(ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id())


def _apply_noactivate_and_exclude(hwnd: int, exclude: bool = True) -> None:
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, user32.GetWindowLongW(hwnd, GWL_EXSTYLE) | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        if exclude:
            user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
    except Exception:  # noqa: BLE001
        pass


def _quietly(call: Optional[Callable[..., Any]], *args: Any) -> Any:
    if call is None:
        return None
    try:
        return call(*args)
    except Exception as exc:  # noqa: BLE001 - a button must never take the dog down
        logger.debug("Overlay callback failed: %s", exc)
        return None


class FloatingAvatarOverlay:
    """What the rest of the program sees of the dog. Safe to call from any thread."""

    def __init__(
        self,
        on_stop: Optional[Callable[[], None]] = None,
        on_toggle_pause: Optional[Callable[[], bool]] = None,
        on_cancel_task: Optional[Callable[[], None]] = None,
        on_toggle_mute: Optional[Callable[[], bool]] = None,
        on_toggle_record: Optional[Callable[[], None]] = None,
        on_play_workflow: Optional[Callable[[], None]] = None,
        on_send_text: Optional[Callable[[str], None]] = None,
        on_typing_activity: Optional[Callable[[bool], None]] = None,
        on_cycle_mode: Optional[Callable[[], str]] = None,
        on_confirm_action: Optional[Callable[[bool], None]] = None,
        initial_mode: str = "drive",
        ptt_mode: bool = False,
        initial_workflow_name: str = "",
        sprite_dir: Optional[Path] = None,
        wander_when_idle: bool = True,
        settings_path: Optional[Path] = None,
        show_in_captures: bool = False,
    ) -> None:
        self._on_stop = on_stop
        self._on_toggle_pause = on_toggle_pause
        self._on_cancel_task = on_cancel_task
        self._on_toggle_mute = on_toggle_mute
        self._on_toggle_record = on_toggle_record
        self._on_play_workflow = on_play_workflow
        self._on_send_text = on_send_text
        self._on_typing_activity = on_typing_activity
        self._on_cycle_mode = on_cycle_mode
        self._on_confirm_action = on_confirm_action
        self._initial_mode = initial_mode
        self._ptt_mode = ptt_mode
        self._sprite_dir = Path(sprite_dir) if sprite_dir is not None else SPRITE_DIR
        self._wander_when_idle = bool(wander_when_idle)
        self._settings_path = Path(settings_path) if settings_path else None  # his size and place, kept between starts
        self._show_in_captures = bool(show_in_captures)
        self._queue: queue.Queue[tuple] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ready = threading.Event()
        self._window: Optional[_DogWindow] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_tk_loop, name="floating_avatar_ui", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.5)

    def stop(self) -> None:
        self._running = False
        self._queue.put(("quit", None))

    def _post(self, kind: str, payload: Any = None) -> None:
        if self._running:
            self._queue.put((kind, payload))

    def set_state(self, state: str, action_text: str = "") -> None:
        self._post("state", (state, action_text))

    def set_user_text(self, text: str) -> None:
        """Kept for callers: the dog shows only his own words."""

    def set_assistant_text(self, text: str, append: bool = False, ttl_sec: float = BUBBLE_AUTO_HIDE_SEC) -> None:
        if text:
            self._post("assistant_text", (text, append, float(ttl_sec)))

    def hide_bubble(self) -> None:
        self._post("hide_bubble")

    def question_over(self) -> None:
        """His question was answered or taken back. Until then it stays above him, whatever else he says or does."""
        self._post("question_over")

    def set_recording(self, is_recording: bool, event_count: int = 0) -> None:
        app_link.tell("recording", on=bool(is_recording), count=int(event_count or 0))
        self._post("recording", (is_recording, event_count))

    def set_workflow_ready(self, workflow_name: str) -> None:
        """Kept for callers: nothing to show."""

    def set_plan_status(self, plan_text: str) -> None:
        self._post("plan_status", plan_text)

    def set_paused(self, paused: bool) -> None:
        app_link.tell("paused", on=bool(paused))
        self._post("paused", bool(paused))

    def toggle_text_chat(self) -> None:
        self._post("toggle_chat")

    # --- the dog himself ---
    def ask(self, action: str, place: str = "", window: str = "", after: bool = False, timeout: float = 1.5) -> Tuple[bool, str]:
        """Have him do one of dog_body.ACTIONS. Returns (done, what he says about it)."""
        if not self._running or self._window is None:
            return False, "I'm not on the screen right now."
        answer: queue.Queue[Tuple[bool, str]] = queue.Queue(1)
        self._queue.put(("ask", (action, place, window, after, answer)))
        try:
            return answer.get(timeout=timeout)
        except queue.Empty:
            return False, "I didn't manage that."

    def trigger_behavior(self, action: str) -> None:
        """Like `ask`, without waiting for the answer."""
        self._post("ask", (action, "", "", False, None))

    def calm(self) -> None:
        """The owner said stop: he also stops playing."""
        self._post("calm")

    def status(self) -> Dict[str, Any]:
        """Where he is and what he is doing."""
        window = self._window
        return window.body.status() if self._running and window is not None else {"visible": False}

    def make_way(self, x: int, y: int, seconds: float = 0.8) -> None:
        """The agent is about to click at (x, y). If the dog is in front of it, the click goes through him."""
        window = self._window
        if self._running and window is not None:
            window.make_way(x, y, seconds)

    def _run_tk_loop(self) -> None:
        window: Optional[_DogWindow] = None
        try:
            import tkinter as tk

            window = self._window = _DogWindow(self, tk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("The dog can't be shown (%s).", exc)
            self._running = False
            self._ready.set()
            return
        self._ready.set()
        try:
            window.root.mainloop()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Floating avatar loop exited: %s", exc)
        finally:
            self._running = False
            # Tk ends the whole program when its pictures and windows are freed on another thread than this one.
            self._window = None
            window.__dict__.clear()
            del window
            gc.collect()


class _DogWindow:
    """Everything that is drawn. Only the overlay's own thread touches it, except `make_way` and reading `body.status()`."""

    def __init__(self, owner: FloatingAvatarOverlay, tk: Any) -> None:
        self.o, self.tk = owner, tk
        in_front = _foreground()
        root = self.root = tk.Tk()
        root.withdraw()  # hidden until it can no longer take the focus
        self._make_floating(root, "WinLiveDogAvatarOverlay")
        self.canvas = tk.Canvas(root, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        saved = self._load_settings()
        self._looks: Dict[float, Tuple[Dict[str, Any], int]] = {}
        self.screen = root.winfo_screenwidth(), root.winfo_screenheight()
        scale = saved.get("size", 1.0) if saved.get("size") in SIZES else 1.0
        geo = self._use_size(scale)
        self.body = DogBody(geo, set(self.sprites), wander=owner._wander_when_idle and bool(saved.get("wander", True)), home=str(saved.get("place", "")))
        self._saved = self._settings_now()

        self.msg = self.sub = self.reply = ""
        self.bubble = self.confirm = False
        self.bubble_side = -1
        self.bubble_hide_at = 0.0
        self.paused = self.dragging = self.visible = False
        self.solid_at = 0.0  # when clicks stop going through him again; 0 = they don't
        self.chat: Optional[Any] = None
        self._chat_restore = 0
        self._drag = {"dx": 0, "dy": 0, "x": 0, "y": 0, "moved": False}
        self._at: Tuple[int, int] = (-10**6, 0)
        self._shown = ""

        self.ball = tk.Toplevel(root)
        self.ball.withdraw()
        self._make_floating(self.ball, "WinLiveTennisBall")
        c = tk.Canvas(self.ball, width=BALL, height=BALL, bg=TRANSPARENT_KEY, highlightthickness=0, bd=0)
        c.pack()
        c.create_oval(2, 2, BALL - 2, BALL - 2, fill="#D9F936", outline="#1F2937", width=2)
        c.create_arc(5, 6, 17, 22, start=295, extent=130, style="arc", outline="#FFFFFF", width=2)
        c.create_arc(11, 6, 23, 22, start=115, extent=130, style="arc", outline="#FFFFFF", width=2)
        self._ball_shown = False

        self.hwnd = self.ball_hwnd = 0
        if sys.platform == "win32":
            self.hwnd, self.ball_hwnd = _hwnd_of(root), _hwnd_of(self.ball)
            _apply_noactivate_and_exclude(self.ball_hwnd, not owner._show_in_captures)
            _apply_noactivate_and_exclude(self.hwnd, not owner._show_in_captures)
            if in_front and _foreground() in {self.hwnd, self.ball_hwnd}:  # Tk activates the first window it makes: give the keyboard back
                ctypes.windll.user32.SetForegroundWindow(wintypes.HWND(in_front))
        self.menu = self._build_menu()
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag_to)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Button-3>", self._right_click)
        self._build()
        self._draw()
        root.after(TICK_MS, self._tick)

    def _make_floating(self, win: Any, title: str) -> None:
        win.title(title)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            win.attributes("-transparentcolor", TRANSPARENT_KEY)

    # --- his size and his settings ---
    def _use_size(self, scale: float) -> Geometry:
        """Load his pictures at this size (kept, so changing back is instant)."""
        if scale not in self._looks:
            looks: Dict[str, Any] = {}
            width, height = int(212 * scale), int(round(196 * scale))
            try:
                from PIL import ImageOps, ImageTk

                for key in _STILL + _MOVING:
                    path = self.o._sprite_dir / f"{key}.png"
                    if not path.exists():
                        continue
                    im = _prepare_chroma_pil_image(path, height=height)
                    width = max(width, im.width)
                    if key in _STILL:
                        looks[key] = ImageTk.PhotoImage(im, master=self.root)
                    else:
                        looks[f"{key}_r"] = ImageTk.PhotoImage(im, master=self.root)
                        looks[f"{key}_l"] = ImageTk.PhotoImage(ImageOps.mirror(im), master=self.root)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Dog sprite load failed (%s); falling back to orb.", exc)
                looks = {}
            self._looks[scale] = looks, width
        self.sprites, width = self._looks[scale]
        self.geo = Geometry(*self.screen, scale=scale, sprite_w=width)
        return self.geo

    def _load_settings(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.o._settings_path.read_text(encoding="utf-8")) if self.o._settings_path else {}
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _settings_now(self) -> Dict[str, Any]:
        b = self.body
        return {"size": b.scale, "place": b.home_name if b.home_name in PLACES else "", "wander": b.wander}

    def _keep_settings(self) -> None:
        now = self._settings_now()
        if now == self._saved or self.o._settings_path is None or self.body.travelling:
            return
        self._saved = now
        try:
            self.o._settings_path.parent.mkdir(parents=True, exist_ok=True)
            self.o._settings_path.write_text(json.dumps(now), encoding="utf-8")
        except OSError as exc:
            logger.debug("The dog's settings were not saved: %s", exc)

    # --- drawing ---
    def _round(self, x1: float, y1: float, x2: float, y2: float, r: float, **kw: Any) -> int:
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return self.canvas.create_polygon(pts, smooth=True, **kw)

    def _build(self) -> None:
        """Lay everything out for his present size."""
        c, g = self.canvas, self.geo
        c.delete("all")
        c.configure(width=g.win_w, height=g.win_h)
        self.root.geometry(f"{g.win_w}x{g.win_h}")
        self._at = (-10**6, 0)
        if self.sprites:
            self._shown = self.body.sprite if self.body.sprite in self.sprites else "idle"
            c.create_image(g.dog_cx, g.dog_cy, image=self.sprites.get(self._shown), anchor="center", tags="dog")
        else:
            c.create_oval(g.dog_cx - 38, g.dog_cy - 38, g.dog_cx + 38, g.dog_cy + 38, fill="#1B2845", outline="#60A5FA", width=2, tags="dog")
        for i, (text, colour, size) in enumerate((("z", "#93C5FD", 12), ("Z", "#DBEAFE", 16))):
            c.create_text(0, 0, text=text, fill=colour, font=("Segoe UI", size, "bold"), state="hidden", tags=("zzz", f"z{i}"))
        self._build_buttons()
        self._draw_bubble()

    def _build_buttons(self) -> None:
        c, x, y = self.canvas, self.geo.dog_cx - 108, self.geo.pill_dy
        font = ("Segoe UI", 8, "bold")
        c.delete("ctrl")
        self._round(x, y + 4, x + 216, y + 32, 11, fill="#0F172A", outline="#334155", width=1.4, tags="ctrl")
        fill, line = ("#D97706", "#FBBF24") if self.paused else ("#1E293B", "#475569")
        self._round(x + 5, y + 8, x + 88, y + 28, 7, fill=fill, outline=line, width=1.0, tags=("ctrl", "b_pause"))
        c.create_text(x + 46, y + 18, text="▶ Play" if self.paused else "⏸ Pause", fill="#F8FAFC", font=font, tags=("ctrl", "b_pause"))
        self._round(x + 93, y + 8, x + 158, y + 28, 7, fill="#991B1B", outline="#EF4444", width=1.0, tags=("ctrl", "b_stop"))
        c.create_text(x + 125, y + 18, text="■ Stop", fill="#FFFFFF", font=font, tags=("ctrl", "b_stop"))
        self._round(x + 163, y + 8, x + 211, y + 28, 7, fill="#1D4ED8", outline="#60A5FA", width=1.0, tags=("ctrl", "b_chat"))
        c.create_text(x + 187, y + 18, text="💬", fill="#FFFFFF", font=font, tags=("ctrl", "b_chat"))
        self._round(x - 2, y + 35, x + 218, y + 53, 8, fill="#111827", outline="#334155", width=1.0, tags="ctrl")
        c.create_text(x + 108, y + 44, text="F6 Pause/Play • Esc×2 Stop • F7 Chat", fill="#93C5FD", font=("Segoe UI", 7, "bold"), tags="ctrl")

    def _draw_bubble(self) -> None:
        """His speech bubble, on the side of him where there is room for it."""
        c, g = self.canvas, self.geo
        c.delete("bubble")
        if not self.bubble:
            return
        middle = self.body.x + g.dog_cx
        self.bubble_side = -1 if middle - g.gap - g.BUBBLE >= 4 else 1
        x1 = g.dog_cx - g.gap - g.BUBBLE if self.bubble_side < 0 else g.dog_cx + g.gap
        x2 = x1 + g.BUBBLE
        text = c.create_text(x1 + 16, 0, anchor="nw", width=g.BUBBLE - 42, text=self.msg, fill="#111827", font=("Segoe UI", 10, "bold"), tags="bubble")
        box = c.bbox(text) or (0, 0, 0, 20)
        foot = 40 if self.confirm else 20 if self.sub else 0
        h = max(56, box[3] - box[1] + 26 + foot)
        y1 = min(62 + min(g.pill_dy, 82), g.win_h - h - 4)
        y2 = y1 + h
        self._round(x1, y1, x2, y2, 18, fill="#FFFFFF", outline="#1F2937", width=2, tags=("bubble", "under"))
        edge, out = (x2, 1) if self.bubble_side < 0 else (x1, -1)
        c.create_polygon(edge - 4 * out, y1 + 16, edge + 18 * out, y1 + 30, edge - 4 * out, y1 + 40, fill="#FFFFFF", outline="#1F2937", width=2, tags=("bubble", "under"))
        c.create_rectangle(edge - 7 * out, y1 + 18, edge - 1.5 * out, y1 + 38, fill="#FFFFFF", outline="", tags=("bubble", "under"))
        c.tag_raise(text)
        c.move(text, 0, y1 + 13)
        if self.confirm:
            font, mid = ("Segoe UI", 8, "bold"), (x1 + x2) // 2
            self._round(x1 + 16, y2 - 36, mid - 5, y2 - 10, 9, fill="#15803D", outline="#14532D", width=1.4, tags=("bubble", "b_yes"))
            c.create_text((x1 + 16 + mid - 5) // 2, y2 - 23, text="✓ YES", fill="#FFFFFF", font=font, tags=("bubble", "b_yes"))
            self._round(mid + 5, y2 - 36, x2 - 16, y2 - 10, 9, fill="#B91C1C", outline="#7F1D1D", width=1.4, tags=("bubble", "b_no"))
            c.create_text((mid + 5 + x2 - 16) // 2, y2 - 23, text="✗ NO", fill="#FFFFFF", font=font, tags=("bubble", "b_no"))
        else:
            if self.sub:
                c.create_text(x1 + 16, y2 - 24, anchor="nw", text=self.sub[:44], fill="#4B5563", font=("Segoe UI", 8), tags="bubble")
            c.create_text(x2 - 14, y1 + 13, text="×", fill="#6B7280", font=("Segoe UI", 11, "bold"), tags=("bubble", "b_close"))

    def _say(self, text: str, sub: str = "", ttl: float = BUBBLE_AUTO_HIDE_SEC, confirm: bool = False) -> None:
        text = " ".join((text or "").split())
        self.msg = text if len(text) <= BUBBLE_CHARS else text[:BUBBLE_CHARS - 1].rstrip() + "…"
        self.sub, self.confirm, self.bubble = sub, confirm, True
        self.bubble_hide_at = 0.0 if confirm or ttl <= 0 else time.monotonic() + max(ttl, len(self.msg) / 18.0)
        self._draw_bubble()

    def _hush(self) -> None:
        if self.bubble:
            self.bubble = self.confirm = False
            self._draw_bubble()

    @staticmethod
    def _show_window(win: Any, hwnd: int, show: bool) -> None:
        if hwnd:  # Tk's own deiconify would take the keyboard from what the user is typing in
            ctypes.windll.user32.ShowWindow(hwnd, 4 if show else 0)  # 4: show without activating
        else:
            win.deiconify() if show else win.withdraw()

    def _draw(self) -> None:
        b, g, c = self.body, self.geo, self.canvas
        visible = not b.hidden or self.confirm
        at = int(round(b.x)), int(round(b.y))
        if at != self._at:
            self._at = at
            self.root.geometry(f"+{at[0]}+{at[1]}")
        if visible != self.visible:
            self.visible = visible
            self._show_window(self.root, self.hwnd, visible)
        if b.sprite != self._shown and b.sprite in self.sprites:
            self._shown = b.sprite
            c.itemconfigure("dog", image=self.sprites[b.sprite])
        lift = b.bob - math.sin(b.bounce * math.pi) * 7.5
        if self.sprites:
            c.coords("dog", g.dog_cx, g.dog_cy + lift)
        c.itemconfigure("zzz", state="hidden" if b.zzz is None else "normal")
        if b.zzz is not None:
            for i in range(2):
                z = (b.zzz + 1.2 * i) % 2.4
                c.coords(f"z{i}", g.dog_cx + (38 + 14 * i + math.sin(z * 2.4) * 7) * g.scale, g.dog_cy + (16 - 6 * i - z * 23) * g.scale)
        ball = b.ball if visible else None
        if ball is not None:
            self.ball.geometry(f"{BALL}x{BALL}+{int(ball[0])}+{int(ball[1])}")
        if (ball is not None) != self._ball_shown:
            self._ball_shown = ball is not None
            self._show_window(self.ball, self.ball_hwnd, self._ball_shown)
        if self.bubble and not self.dragging:
            middle = b.x + g.dog_cx
            if (self.bubble_side < 0 and middle - g.gap - g.BUBBLE < 0) or (self.bubble_side > 0 and middle + g.gap + g.BUBBLE > g.screen_w):
                self._draw_bubble()

    # --- time and messages ---
    def _tick(self) -> None:
        while True:
            try:
                kind, payload = self.o._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "quit":
                self.o._running = False
                break
            try:
                self._handle(kind, payload)
            except Exception as exc:  # noqa: BLE001 - one bad message must not freeze him
                logger.debug("Overlay message %s failed: %s", kind, exc)
        if not self.o._running:
            self._close_chat()
            _quietly(self.root.destroy)
            return
        now = time.monotonic()
        if self.bubble and self.bubble_hide_at and now >= self.bubble_hide_at:
            self._hush()
        if self.solid_at and now >= self.solid_at:
            self.solid_at = 0.0
            self._let_clicks_through(False)
        if self.body.scale != self.geo.scale:
            self.body.resize(self._use_size(self.body.scale), set(self.sprites))
            self._build()
        self.body.tick(now, bubble=self.bubble, chat=self.chat is not None, dragging=self.dragging)
        if self.body.late:
            self._say(self.body.late)
            self.body.late = ""
        self._draw()
        self._keep_settings()
        self.root.after(TICK_MS, self._tick)

    def _handle(self, kind: str, payload: Any) -> None:
        body = self.body
        if kind == "ask":
            action, place, window, after, answer = payload
            result = body.ask(action, place, window, after)
            if answer is not None:
                answer.put(result)
        elif kind == "calm":
            body.calm()
        elif kind == "toggle_chat":
            self._toggle_chat()
        elif kind == "paused":
            self.paused = bool(payload)
            self._build_buttons()
        elif kind == "hide_bubble":
            self._hush()
        elif kind == "state":
            mode, text = payload
            body.set_mode(mode or "idle")
            if body.mode == "confirm":
                self._say(text or "May I do this?", confirm=True)
            elif self.confirm:
                pass  # his question waits for the answer
            elif body.mode == "speaking" and text:
                self._say(text)
            elif body.mode == "done" and text:
                self._say(text, sub="Done.", ttl=5.5)
        elif kind == "question_over":
            if self.confirm:
                self._hush()
        elif kind == "plan_status":
            if self.bubble and not self.confirm and payload:
                self.sub = str(payload)
                self._draw_bubble()
        elif kind == "assistant_text":
            text, append, ttl = payload
            self.reply = (self.reply + text).strip() if append else text.strip()
            body.heard_himself()
            if not self.confirm:
                self._say(self.reply, ttl=ttl)
        elif kind == "recording":
            if payload[0]:
                body.set_mode("recording")
            elif body.mode == "recording":
                body.set_mode("idle")

    # --- clicks meant for what is behind him ---
    def make_way(self, x: int, y: int, seconds: float) -> None:
        if self.hwnd and self.visible and 0 <= x - self._at[0] <= self.geo.win_w and 0 <= y - self._at[1] <= self.geo.win_h:
            self.solid_at = time.monotonic() + seconds
            self._let_clicks_through(True)

    def _let_clicks_through(self, through: bool) -> None:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT if through else style & ~WS_EX_TRANSPARENT)

    # --- the text box ---
    def _typing(self, active: bool) -> None:
        _quietly(self.o._on_typing_activity, active)

    def _close_chat(self, _event: Any = None) -> None:
        win, self.chat = self.chat, None
        if win is not None:
            _quietly(win.destroy)
            self._typing(False)
        back, self._chat_restore = self._chat_restore, 0
        if sys.platform == "win32" and back and ctypes.windll.user32.IsWindow(back):
            ctypes.windll.user32.SetForegroundWindow(back)

    def _toggle_chat(self) -> None:
        if self.chat is not None:
            self._close_chat()
            return
        tk, g = self.tk, self.geo
        self.body.show()
        if sys.platform == "win32":
            self._chat_restore = _foreground()
        win = tk.Toplevel(self.root)
        win.title("WinLiveTextChat")
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg="#161922", highlightbackground="#60A5FA", highlightthickness=1)
        w, h = 312, 40
        top = int(self.body.y) + g.pill_dy  # where the buttons above his head begin
        x = min(max(12, int(self.body.x) + g.dog_cx - w // 2), self.screen[0] - w - 12)
        win.geometry(f"{w}x{h}+{x}+{top - h - 6 if top - h - 6 >= 12 else int(self.body.y) + g.win_h + 6}")
        if sys.platform == "win32" and not self.o._show_in_captures:
            _quietly(lambda: ctypes.windll.user32.SetWindowDisplayAffinity(_hwnd_of(win), WDA_EXCLUDEFROMCAPTURE))
        entry = tk.Entry(win, bg="#0F131C", fg="#F3F6FC", insertbackground="#60A5FA", relief="flat", font=("Segoe UI", 10))
        entry.pack(side="left", fill="both", expand=True, padx=(10, 6), pady=6)

        def submit(_event: Any = None) -> None:
            text = entry.get().strip()
            self._close_chat()
            if text:
                _quietly(self.o._on_send_text, text)

        tk.Button(win, text="Send", command=submit, bg="#2563EB", fg="#FFFFFF", activebackground="#1D4ED8", activeforeground="#FFFFFF", relief="flat",
                  font=("Segoe UI", 9, "bold"), padx=10, cursor="hand2").pack(side="right", padx=(0, 8), pady=5)
        entry.bind("<Return>", submit)
        entry.bind("<Key>", lambda _e: self._typing(True))
        win.bind("<Escape>", self._close_chat)
        win.focus_force()
        entry.focus_set()
        self._typing(True)
        self.chat = win

    # --- mouse and menu ---
    def _build_menu(self) -> Any:
        look = {"tearoff": 0, "bg": "#1F2937", "fg": "#F9FAFB", "activebackground": "#2563EB", "activeforeground": "#FFFFFF"}
        menu = self.tk.Menu(self.root, **look)

        def add(parent: Any, label: str, action: str, place: str = "", window: str = "") -> None:
            parent.add_command(label=label, command=lambda: self._from_menu(action, place, window))

        def group(label: str, rows: Tuple[Tuple[str, ...], ...]) -> None:
            sub = self.tk.Menu(menu, **look)
            for row in rows:
                add(sub, *row)
            menu.add_cascade(label=label, menu=sub)

        o = self.o
        menu.add_command(label="Type to dog (F7)", command=self._toggle_chat)
        menu.add_separator()
        group("Go to", tuple((p.capitalize(), "go", p) for p in PLACES if p != "other side"))
        add(menu, "Follow my mouse", "follow")
        add(menu, "Stay here", "stay")
        add(menu, "Wander around", "wander")
        group("Tricks", (("Play fetch!", "fetch"), ("Sit on a window", "sit", "", "window"), ("Sit", "sit"), ("Lie down", "laydown"), ("Take a nap", "sleep"),
                         ("Wake up", "wake"), ("Dance", "dance"), ("Jump", "jump"), ("Be silly", "silly")))
        group("Size", (("Bigger", "bigger"), ("Smaller", "smaller"), ("Normal", "normal_size")))
        add(menu, "Hide (F7 brings him back)", "hide")
        menu.add_separator()
        if o._on_toggle_record:
            menu.add_command(label="Record / Stop (F9)", command=lambda: _quietly(o._on_toggle_record))
        if o._on_play_workflow:
            menu.add_command(label="Play workflow (F10)", command=lambda: _quietly(o._on_play_workflow))
        if o._on_cycle_mode:
            menu.add_command(label="Cycle mode", command=lambda: _quietly(o._on_cycle_mode))
        menu.add_separator()
        menu.add_command(label="Hide bubble", command=lambda: None if self.confirm else self._hush())
        menu.add_command(label="Close avatar", command=self._quit)
        return menu

    def _from_menu(self, action: str, place: str = "", window: str = "") -> None:
        ok, said = self.body.ask(action, place, window)
        if not ok or action == "hide":
            self._say(said)

    def _quit(self) -> None:
        self.o._running = False  # the next tick closes the window
        _quietly(self.o._on_stop)

    def _under_mouse(self) -> Tuple[str, ...]:
        return tuple(self.canvas.gettags("current"))

    def _press(self, event: Any) -> None:
        tags = self._under_mouse()
        if "b_pause" in tags:
            paused = _quietly(self.o._on_toggle_pause)
            self.paused = (not self.paused) if paused is None else bool(paused)
            self._build_buttons()
        elif "b_stop" in tags:
            _quietly(self.o._on_cancel_task or self.o._on_stop)
            self.body.calm()
            self.paused = False
            self._build_buttons()
        elif "b_chat" in tags:
            self._toggle_chat()
        elif "b_yes" in tags or "b_no" in tags:
            self._hush()
            _quietly(self.o._on_confirm_action, "b_yes" in tags)
        elif "b_close" in tags:
            self._hush()
        elif "ctrl" not in tags:
            self.dragging = True
            self._drag = {"dx": event.x_root - self._at[0], "dy": event.y_root - self._at[1], "x": event.x_root, "y": event.y_root, "moved": False}

    def _drag_to(self, event: Any) -> None:
        d = self._drag
        if not self.dragging:
            return
        if not d["moved"]:
            if max(abs(event.x_root - d["x"]), abs(event.y_root - d["y"])) <= 4:
                return
            d["moved"] = True
            self.body.picked_up()
        self.body.x, self.body.y = float(event.x_root - d["dx"]), float(event.y_root - d["dy"])

    def _release(self, _event: Any) -> None:
        if not self.dragging:
            return
        self.dragging = False
        if self._drag["moved"]:
            self.body.dropped()
        elif "dog" in self._under_mouse():
            if self.o._on_toggle_mute is not None:
                muted = _quietly(self.o._on_toggle_mute)
                self.body.set_mode("muted" if muted else "listening")
                self._say("Muted." if muted else "Listening.", ttl=2.0)
            elif self.body.mode in IDLE:
                self.body.ask("silly" if random.random() < 0.6 else "fetch")

    def _right_click(self, event: Any) -> None:
        try:
            self.menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu.grab_release()


__all__ = ["SPRITE_DIR", "STATE_TO_SPRITE", "FloatingAvatarOverlay", "resolve_sprite_path"]
