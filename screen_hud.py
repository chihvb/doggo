"""Full-screen click-through layer: live click ripples, target boxes, and Teach-Mode on-screen annotations.

Uses WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW + WDA_EXCLUDEFROMCAPTURE so it:
  1. Never steals focus from any app
  2. Never intercepts a single mouse click (100% click-through)
  3. Never appears in screenshots captured by mss for Gemini 4 Live
"""

from __future__ import annotations

import ctypes
import logging
import queue
import sys
import threading
import time
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

TRANSPARENT_KEY = "#010203"
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000


class ScreenHUD:
    """Thread-safe full-screen transparent click-through overlay for click ripples & teach-mode annotations."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ready = threading.Event()
        self._screen_w = 1920
        self._screen_h = 1080

    def start(self) -> None:
        if self._running or sys.platform != "win32":
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="screen_hud", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.5)

    def stop(self) -> None:
        self._running = False
        self._queue.put(("quit", None))

    def flash_click(self, x_px: int, y_px: int, label: str = "", color: str = "#38BDF8") -> None:
        """Flash a brief glowing click ripple & label at screen coordinates (x_px, y_px)."""
        if self._running:
            self._queue.put(("ripple", (int(x_px), int(y_px), (label or "")[:36], color, time.monotonic() + 1.1)))

    def show_annotation(
        self,
        shape: str,
        x_norm: int,
        y_norm: int,
        label: str = "",
        color: str = "#22C55E",
        duration_sec: float = 8.0,
    ) -> None:
        """Draw a persistent Teach-Mode annotation (circle | box | pointer | note) at normalized 0..1000 coords."""
        if self._running:
            self._queue.put(
                (
                    "annotate",
                    (
                        shape.lower(),
                        max(0, min(1000, int(x_norm))),
                        max(0, min(1000, int(y_norm))),
                        (label or "")[:80],
                        color or "#22C55E",
                        time.monotonic() + max(1.0, float(duration_sec)),
                    ),
                )
            )

    def clear_annotations(self) -> None:
        if self._running:
            self._queue.put(("clear", None))

    def _run_loop(self) -> None:
        try:
            import tkinter as tk
        except Exception as exc:
            logger.debug("ScreenHUD unavailable (%s).", exc)
            self._running = False
            self._ready.set()
            return

        root = tk.Tk()
        root.title("DoggoScreenHUD")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=TRANSPARENT_KEY)

        self._screen_w = root.winfo_screenwidth()
        self._screen_h = root.winfo_screenheight()
        root.geometry(f"{self._screen_w}x{self._screen_h}+0+0")

        try:
            root.attributes("-transparentcolor", TRANSPARENT_KEY)
            root.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd,
                GWL_EXSTYLE,
                ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            )
            user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception as exc:
            logger.debug("HUD Win32 style setup skipped: %s", exc)

        canvas = tk.Canvas(
            root,
            width=self._screen_w,
            height=self._screen_h,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill="both", expand=True)

        active_items: List[Tuple[float, List[int]]] = []

        def _clear_all():
            for _, ids in active_items:
                for cid in ids:
                    try:
                        canvas.delete(cid)
                    except Exception:
                        pass
            active_items.clear()

        def _tick():
            if not self._running:
                try:
                    root.destroy()
                except Exception:
                    pass
                return

            now = time.monotonic()
            # Expire finished ripples / annotations
            kept: List[Tuple[float, List[int]]] = []
            for exp, ids in active_items:
                if now >= exp:
                    for cid in ids:
                        try:
                            canvas.delete(cid)
                        except Exception:
                            pass
                else:
                    kept.append((exp, ids))
            active_items[:] = kept

            while True:
                try:
                    kind, payload = self._queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "quit":
                    self._running = False
                    try:
                        root.destroy()
                    except Exception:
                        pass
                    return
                if kind == "clear":
                    _clear_all()
                elif kind == "ripple":
                    x, y, lbl, col, exp = payload
                    ids = [
                        canvas.create_oval(x - 24, y - 24, x + 24, y + 24, outline=col, width=3),
                        canvas.create_oval(x - 10, y - 10, x + 10, y + 10, outline="#FFFFFF", width=2),
                    ]
                    if lbl:
                        ids.append(
                            canvas.create_rectangle(
                                x + 16, y - 24, x + 26 + len(lbl) * 7, y - 2,
                                fill="#111827", outline=col, width=1.5,
                            )
                        )
                        ids.append(
                            canvas.create_text(
                                x + 22, y - 13, anchor="w", text=lbl,
                                fill="#F8FAFC", font=("Segoe UI", 9, "bold"),
                            )
                        )
                    active_items.append((exp, ids))
                elif kind == "annotate":
                    shape, xn, yn, lbl, col, exp = payload
                    x = int(round(xn / 1000.0 * self._screen_w))
                    y = int(round(yn / 1000.0 * self._screen_h))
                    ids: List[int] = []
                    if shape == "box":
                        ids.append(canvas.create_rectangle(x - 48, y - 26, x + 48, y + 26, outline=col, width=3))
                    elif shape == "pointer":
                        ids.append(canvas.create_line(x + 48, y - 48, x + 6, y - 6, fill=col, width=4, arrow="last"))
                        ids.append(canvas.create_oval(x - 10, y - 10, x + 10, y + 10, outline=col, width=3))
                    elif shape == "note":
                        pass
                    else:  # circle
                        ids.append(canvas.create_oval(x - 32, y - 32, x + 32, y + 32, outline=col, width=4))
                        ids.append(canvas.create_oval(x - 40, y - 40, x + 40, y + 40, outline="#FFFFFF", width=1.5))
                    if lbl:
                        box_w = min(380, max(90, len(lbl) * 8 + 20))
                        bx = min(self._screen_w - box_w - 16, max(16, x - box_w // 2))
                        by = max(16, y - 68)
                        ids.append(canvas.create_rectangle(bx, by, bx + box_w, by + 28, fill="#0F172A", outline=col, width=2))
                        ids.append(
                            canvas.create_text(
                                bx + 10, by + 14, anchor="w", text=lbl,
                                fill="#F8FAFC", font=("Segoe UI", 10, "bold"),
                            )
                        )
                    active_items.append((exp, ids))

            root.after(50, _tick)

        self._ready.set()
        root.after(50, _tick)
        try:
            root.mainloop()
        except Exception:
            pass
        finally:
            self._running = False
