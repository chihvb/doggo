"""Colours, type and the small building blocks of the app's window. Every colour is a (light, dark) pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import customtkinter as ctk
from PIL import Image

from app_paths import code_dir

# His hoodie, his fur, his sneakers.
PAGE = ("#EDF1F5", "#161A20")
CARD = ("#FFFFFF", "#1F252D")
FIELD = ("#F5F8FA", "#171C22")
LINE = ("#D3DCE5", "#323C48")
INK = ("#1D2630", "#E9EEF3")
SOFT = ("#566575", "#A0AEBC")
DENIM = ("#3E658A", "#47719A")
DENIM_OVER = ("#33567A", "#537FA9")
MINE = ("#DCE7F1", "#2B3B4C")
FUR = ("#F6E6CC", "#3B3223")
FUR_INK = ("#6B4412", "#F0CF98")
STOP = ("#AF433A", "#B9554B")
STOP_OVER = ("#97382F", "#C76459")
BAD = ("#A3362D", "#F0988E")
BLUE_INK = ("#3E658A", "#93B8DC")
GOOD = ("#2A7550", "#74C79B")
WHITE = ("#FFFFFF", "#FFFFFF")
OFF = ("#9FAFBE", "#4A5765")

PICTURES = {  # what he is doing -> how he looks
    "asleep": "sleep", "waking": "idle", "idle": "idle", "listening": "listening", "thinking": "thinking", "acting": "acting",
    "speaking": "speaking", "done": "done", "paused": "sit", "ask": "speaking", "hello": "speaking", "key": "thinking",
    "talk": "listening", "privacy": "acting", "control": "done",
}


def font(size: int = 13, bold: bool = False) -> ctk.CTkFont:
    return ctk.CTkFont(family="Segoe UI Semibold" if bold else "Segoe UI", size=size)


_pictures: Dict[Tuple[str, int], ctk.CTkImage] = {}


def forget_pictures() -> None:
    _pictures.clear()


def dog_picture(pose: str, height: int = 132) -> Optional[ctk.CTkImage]:
    name = PICTURES.get(pose, "idle")
    if (name, height) not in _pictures:
        path = Path(code_dir()) / "assets" / "dog_avatar" / f"{name}.png"
        try:
            image = Image.open(path).convert("RGBA")
        except OSError:
            return None
        image = image.crop(image.getbbox() or (0, 0, *image.size))
        scale = min(height / image.height, height / image.width)
        _pictures[(name, height)] = ctk.CTkImage(image, size=(round(image.width * scale), round(image.height * scale)))
    return _pictures[(name, height)]


def text(master: Any, words: str = "", size: int = 13, bold: bool = False, color: Any = INK, wrap: int = 0, **more: Any) -> ctk.CTkLabel:
    return ctk.CTkLabel(master, text=words, font=font(size, bold), text_color=color, wraplength=wrap, justify="left", anchor="w", **more)


def button(master: Any, words: str, command: Callable[[], Any], kind: str = "plain", **more: Any) -> ctk.CTkButton:
    looks: Dict[str, Dict[str, Any]] = {
        "main": dict(fg_color=DENIM, hover_color=DENIM_OVER, text_color=WHITE, height=40, font=font(14, True)),
        "stop": dict(fg_color=STOP, hover_color=STOP_OVER, text_color=WHITE, height=40, font=font(14, True)),
        "plain": dict(fg_color="transparent", hover_color=MINE, text_color=INK, border_width=1, border_color=LINE, height=34, font=font(13)),
        "quiet": dict(fg_color="transparent", hover_color=MINE, text_color=SOFT, height=32, font=font(13)),
    }
    style = {"corner_radius": 9, **looks[kind], **more}
    made = ctk.CTkButton(master, text=words, command=command, **style)
    reachable(made, command)
    return made


def reachable(widget: Any, command: Callable[[], Any]) -> None:
    """Tab reaches it, Space and Enter press it, and one can see where one is (customtkinter's buttons do none of this)."""
    canvas = getattr(widget, "_canvas", None)
    if canvas is None:
        return
    usual = (widget.cget("border_width"), widget.cget("border_color"))

    def press(_event: Any) -> str:
        if widget.cget("state") != "disabled":
            command()
        return "break"

    canvas.configure(takefocus=1)
    canvas.bind("<space>", press, add="+")
    canvas.bind("<Return>", press, add="+")
    canvas.bind("<FocusIn>", lambda _e: widget.configure(border_width=2, border_color=FUR_INK), add="+")
    canvas.bind("<FocusOut>", lambda _e: widget.configure(border_width=usual[0], border_color=usual[1]), add="+")


def card(master: Any, **more: Any) -> ctk.CTkFrame:
    return ctk.CTkFrame(master, fg_color=CARD, corner_radius=14, border_width=1, border_color=LINE, **more)


class Scroll(ctk.CTkScrollableFrame):
    """A scrolling area whose bar is there only when there is something to scroll."""

    def __init__(self, master: Any) -> None:
        super().__init__(master, fg_color="transparent", scrollbar_button_color=LINE, scrollbar_button_hover_color=SOFT)
        self.columnconfigure(0, weight=1)
        self._shown, self._waiting = True, False
        self._parent_canvas.configure(yscrollcommand=self._moved)

    def _moved(self, first: str, last: str) -> None:
        self._scrollbar.set(first, last)
        if not self._waiting:  # colouring the bar makes Tk call this again, so do it once things are quiet
            self._waiting = True
            self.after_idle(self._colour)

    def _colour(self) -> None:
        self._waiting = False
        if not self.winfo_exists():
            return
        first, last = self._parent_canvas.yview()
        needed = last - first < 0.999
        if needed != self._shown:
            self._shown = needed
            self._scrollbar.configure(button_color=LINE if needed else PAGE, button_hover_color=SOFT if needed else PAGE)

    def top(self) -> None:
        self._parent_canvas.yview_moveto(0)

    def end(self) -> None:
        self._parent_canvas.yview_moveto(1.0)


def field(master: Any, hint: str = "", **more: Any) -> ctk.CTkEntry:
    return ctk.CTkEntry(master, placeholder_text=hint, height=38, corner_radius=9, fg_color=FIELD, border_color=LINE, border_width=1,
                        text_color=INK, placeholder_text_color=SOFT, font=font(13), **more)


def switch(master: Any, words: str, on: bool, command: Callable[[bool], Any]) -> ctk.CTkSwitch:
    value = ctk.BooleanVar(value=bool(on))
    made = ctk.CTkSwitch(master, text=words, variable=value, font=font(13), text_color=INK, progress_color=DENIM, fg_color=OFF,
                         button_color=WHITE, button_hover_color=WHITE,
                         command=lambda: command(bool(value.get())))
    made.value = value  # keep it alive
    canvas = getattr(made, "_canvas", None)
    if canvas is not None:
        canvas.configure(takefocus=1)
        canvas.bind("<space>", lambda _e: (made.toggle(), "break")[1], add="+")
        canvas.bind("<FocusIn>", lambda _e: made.configure(text_color=FUR_INK), add="+")
        canvas.bind("<FocusOut>", lambda _e: made.configure(text_color=INK), add="+")
    return made


def choice(master: Any, options: Dict[str, str], value: str, command: Callable[[str], Any], **more: Any) -> ctk.CTkOptionMenu:
    """A drop-down: options are {value: words}."""
    by_words = {words: key for key, words in options.items()}
    made = ctk.CTkOptionMenu(master, values=list(options.values()), command=lambda words: command(by_words[words]), height=36, corner_radius=9,
                             fg_color=MINE, button_color=MINE, button_hover_color=LINE, text_color=INK, font=font(13),
                             dropdown_font=font(13), dropdown_fg_color=CARD, dropdown_text_color=INK, dropdown_hover_color=MINE,
                             dynamic_resizing=False, **more)
    made.set(options.get(value, next(iter(options.values()))))
    canvas = getattr(made, "_canvas", None)
    if canvas is not None:
        canvas.configure(takefocus=1)
        for key in ("<space>", "<Return>", "<Down>"):
            canvas.bind(key, lambda _e: (made._open_dropdown_menu(), "break")[1], add="+")
        canvas.bind("<FocusIn>", lambda _e: made.configure(fg_color=FUR, button_color=FUR), add="+")
        canvas.bind("<FocusOut>", lambda _e: made.configure(fg_color=MINE, button_color=MINE), add="+")
    return made
