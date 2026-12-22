"""The app's window: wake the dog, tell him what to do, see what he says, change his settings."""

from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

import app_settings
import doggo_look as look
import key_store
from agent_process import AgentProcess
from app_paths import APP_NAME, LOG_DAYS, VERSION, code_dir, data_dir, is_installed
from config import AppConfig
from doggo_look import BAD, CARD, DENIM, FUR, FUR_INK, GOOD, INK, LINE, MINE, PAGE, SOFT
from doggo_welcome import CONTROL, FREE_PLAN, KEY_PAGE, PRIVACY, HiddenWindows, KeyField, TalkChoice, Welcome
from win_input import INPUT_TAG

STATUS = {
    "asleep": "Asleep. Wake him to begin.",
    "waking": "Waking up…",
    "idle": "Awake. Type what you need.",
    "listening": "Listening. Say what you need, or type it.",
    "thinking": "Thinking…",
    "acting": "Working…",
    "speaking": "Talking to you.",
    "done": "Done.",
    "paused": "Waiting while you use the PC.",
    "ask": "He needs your answer.",
}
IDEAS = ("What can you do?", "Open Notepad and write a shopping list", "Go sit in the corner")
MODES = {"drive": "Do it for me", "guide": "Show me how, I click", "background": "Work in the background where possible", "dry_run": "Only pretend, for testing"}
ASK = {"serious": "Serious things (paying, deleting, passwords)", "pay": "Only paying and deleting for good", "careful": "Everything that could matter"}
SPEEDS = {"slow": "Slow, easy to follow", "normal": "Normal", "fast": "Fast"}
THEMES = {"system": "Like Windows", "light": "Light", "dark": "Dark"}
KEYS = (
    ("Esc twice", "Stop what he's doing"),
    ("Move the mouse", "He waits until you've been still for 3 seconds"),
    ("F6", "Pause and go on"),
    ("F7", "Type to him, wherever you are"),
    ("F8", "Microphone off and on, or hold to talk"),
    ("F9", "Teach him a task by showing it, and again to end"),
    ("F10", "Repeat the task he learned last"),
    ("Ctrl+Alt+Esc", "Close him"),
)
TRICKS = "He knows himself too. Try “go to the top left”, “make yourself smaller”, “sleep on that window”, “hide for a while” or “what are your controls?”."
MAX_BUBBLES = 60


class DoggoApp:
    def __init__(self, agent: Optional[AgentProcess] = None) -> None:
        self.settings = app_settings.load_settings()
        self.agent = agent or AgentProcess()
        self.state, self.ready, self.stopping, self.problem = "asleep", False, False, ""
        self.waiting: List[str] = []  # typed before he was awake
        self.woken_at = 0.0
        self._results: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._bubbles: List[Dict[str, Any]] = []
        self._ask_card: Optional[ctk.CTkFrame] = None
        self._question: Optional[Tuple[str, str]] = None  # what he waits for; stays until it is answered
        self._came_back = False
        self._status_note, self._closed = "", False
        ctk.set_appearance_mode(self.settings["theme"])
        look.forget_pictures()  # they belong to the window that made them
        self.root = ctk.CTk(fg_color=PAGE)
        self.root.title(APP_NAME)
        self.root.minsize(430, 600)
        self._place_window(470, 760)
        self._icon()
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.page: Optional[Any] = None
        self.log_view: Optional[ctk.CTkTextbox] = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.report_callback_exception = self._broken
        # A key that is there already means an existing setup: no need to introduce him again.
        if self.settings["welcomed"] or self.key_count():
            self.show_home()
        else:
            self._show(Welcome(self.root, self))
        self.root.after(80, self._tick)

    # --- helpers ---
    def _place_window(self, width: int, height: int) -> None:
        scale = ctk.ScalingTracker.get_window_scaling(self.root)
        screen_w, screen_h = self.root.winfo_screenwidth() / scale, self.root.winfo_screenheight() / scale
        height = int(min(height, screen_h - 90))
        self.root.geometry(f"{width}x{height}+{int(max(0, (screen_w - width) / 2) * scale)}+{int(max(0, (screen_h - height) / 2 - 20) * scale)}")

    def _icon(self) -> None:
        icon = code_dir() / "assets" / "doggo_icon.ico"
        if icon.exists():
            self.root.iconbitmap(str(icon))
            self.root.after(250, lambda: self.root.iconbitmap(str(icon)))  # customtkinter puts its own there a moment later

    def _broken(self, *error: Any) -> None:
        import traceback

        self.agent.log.append("".join(traceback.format_exception(*error)))

    def in_background(self, work: Callable[[], Any], then: Callable[[Any], None]) -> None:
        """Run `work` on a thread, and `then(its result, or the exception)` on the window's own thread."""
        def run() -> None:
            try:
                result = work()
            except Exception as exc:  # noqa: BLE001
                result = exc
            self._results.put(lambda: then(result))

        threading.Thread(target=run, daemon=True).start()

    def change(self, name: str, value: Any) -> None:
        if self.settings.get(name) != value:
            self.settings[name] = value
            app_settings.save_settings(self.settings)

    @staticmethod
    def key_count() -> int:
        return len(AppConfig.from_env().api_keys)

    def _show(self, page: Any) -> None:
        old, self.page = self.page, page
        page.grid(row=0, column=0, sticky="nsew")
        if old is not None:
            old.destroy()

    # --- the dog ---
    def wake(self) -> None:
        if self.agent.running:
            return
        if not self.key_count():
            self._note("He needs a Gemini key before he can wake up.", "Add a key", self.show_settings)
            return
        self.ready, self.stopping, self.problem, self.woken_at = False, False, "", time.monotonic()
        try:
            self.agent.start(app_settings.build_agent_args(self.settings), app_settings.agent_env(self.settings))
        except OSError as exc:
            self._note(f"Doggo didn't start: {exc}", "Show the log", self.show_log)
            return
        self._set_state("waking")
        self._hide_from_him(True)

    def _hide_from_him(self, on: bool) -> None:
        """While he is awake this window is left out of pictures of the screen, his own included."""
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            user32.SetWindowDisplayAffinity(user32.GetAncestor(self.root.winfo_id(), 2), 0x11 if on else 0)

    def sleep(self, then: Optional[Callable[[], None]] = None) -> None:
        self.stopping = True
        self._set_state(self.state, "Going to sleep…")
        self.in_background(self.agent.stop, lambda _r: then() if then else None)

    def tell(self, words: str) -> None:
        words = " ".join((words or "").split())
        if not words:
            return
        self._bubble("you", words)
        if self.ready and self.agent.say(words):
            self._step_aside()
            return
        self.waiting.append(words)
        if not self.agent.running:
            self.wake()

    def answer(self, yes: bool) -> None:
        if _he_did_it():  # only a person may approve what he wants to do
            return
        away = self._came_back
        self._clear_ask()
        self.agent.say("yes" if yes else "no")
        self._bubble("you", "Yes" if yes else "No")
        self._set_state("acting" if yes else "idle")
        if away:  # the window only came up for the question
            self._step_aside()

    def _step_aside(self) -> None:
        if self.settings["step_aside"] and self._question is None and self.root.state() == "normal":
            self.root.iconify()

    def _come_back(self) -> None:
        if self.root.state() == "iconic":
            self.root.deiconify()

    def _tick(self) -> None:
        try:
            for _ in range(200):
                self._results.get_nowait()()
        except queue.Empty:
            pass
        lines: List[str] = []
        try:
            for _ in range(500):
                kind, data = self.agent.news.get_nowait()
                if kind == "event":
                    self._hear(data)
                elif kind == "log":
                    lines.append(data)
                else:
                    self._ended(int(data or 0))
        except queue.Empty:
            pass
        if lines and self.log_view is not None and self.log_view.winfo_exists():
            self._add_log("".join(lines))
        if self.state == "waking" and time.monotonic() - self.woken_at > 45 and not self._status_note:
            self._set_state("waking", "This takes longer than usual. Is the internet connection all right?")
        self.root.after(80, self._tick)

    def _hear(self, data: Dict[str, Any]) -> None:
        event, words = data["event"], str(data.get("text") or "").strip()
        if event == "ready":
            first, self.ready = not self.ready, True
            self._note("")
            if first:
                sent = [w for w in self.waiting if self.agent.say(w)]
                self.waiting.clear()
                if sent or time.monotonic() - self.woken_at < 60:
                    self._step_aside()
        elif event == "state":
            if self._question is not None:
                return  # his question stays, whatever else he reports: moving the mouse towards it used to remove it
            state = str(data.get("state") or "idle")
            self._set_state(state if state in STATUS else "acting", words if state == "acting" else "")
        elif event == "answered":
            if self._question is not None:
                away = self._came_back
                self._clear_ask()
                self._set_state("idle" if self.settings["talk"] == "type" else "listening")
                if away:
                    self._step_aside()
        elif event == "paused":
            if self._question is None:
                self._set_state("paused" if data.get("on") else "idle" if self.settings["talk"] == "type" else "listening")
        elif event == "heard" and words:
            self._bubble("you", words)
        elif event == "said" and words:
            self._bubble("doggo", words, more=bool(data.get("more")))
        elif event == "ask":
            self._ask(words, str(data.get("detail") or ""))
        elif event == "problem":
            self.problem = words
            wants_key = data.get("kind") in ("key", "quota", "refused")
            self._note(words, "Open Settings" if wants_key else "", self.show_settings if wants_key else None)
            if wants_key and not self.ready:
                self._come_back()

    def _ended(self, code: int) -> None:
        self.ready = False
        self._clear_ask()
        self._set_state("asleep")
        self._hide_from_him(False)
        if not self.stopping and code not in (0, None) and not self.problem:
            self._note("Doggo stopped by himself. The log says why.", "Show the log", self.show_log)
        if not self.stopping:
            self._come_back()
        self.stopping = False
        self.waiting.clear()

    def close(self) -> None:
        """Closing the window ends the dog too; the window goes at once, the dog gets a few seconds to finish."""
        if self._closed:
            return
        self._closed = True
        self.root.withdraw()
        if self.agent.running:
            self.agent.stop()
        for waiting in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.tk.call("after", "cancel", waiting)
        self.root.destroy()

    # --- home ---
    def show_home(self) -> None:
        self.home = page = ctk.CTkFrame(self.root, fg_color="transparent")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(2, weight=1)

        top = look.card(page)
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        top.columnconfigure(1, weight=1)
        self.picture = ctk.CTkLabel(top, text="", width=126, height=140)
        self.picture.grid(row=0, column=0, rowspan=3, padx=(12, 8), pady=12)
        look.text(top, APP_NAME, 24, True).grid(row=0, column=1, sticky="sw", pady=(16, 0))
        self.status = look.text(top, "", 14, color=SOFT, wrap=250)
        self.status.grid(row=1, column=1, sticky="nw", padx=(0, 12))
        self.power = look.button(top, "Wake Doggo", self._power, "main", width=150)
        self.power.grid(row=2, column=1, sticky="nw", pady=(8, 16))

        self.note = ctk.CTkFrame(page, fg_color=FUR, corner_radius=12)
        self.note.columnconfigure(0, weight=1)

        self.talk = look.Scroll(page)
        self.talk.grid(row=2, column=0, sticky="nsew", padx=(16, 4))

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.grid(row=4, column=0, sticky="ew", padx=16, pady=(8, 4))
        row.columnconfigure(0, weight=1)
        self.entry = look.field(row, "Tell Doggo what to do")
        self.entry.configure(height=44)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", lambda _e: self._send())
        look.button(row, "Send", self._send, "main", width=78, height=44).grid(row=0, column=1, padx=(8, 0))

        foot = ctk.CTkFrame(page, fg_color="transparent")
        foot.grid(row=5, column=0, sticky="ew", padx=12, pady=(0, 10))
        foot.columnconfigure(2, weight=1)
        look.button(foot, "Settings", self.show_settings, "quiet", width=82).grid(row=0, column=0)
        look.button(foot, "Help", self.show_help, "quiet", width=60).grid(row=0, column=1)
        look.text(foot, "Esc twice stops him", 12, color=SOFT).grid(row=0, column=2, sticky="e", padx=(0, 8))

        self._show(page)
        spoken, self._bubbles = self._bubbles, []
        for one in spoken:
            self._bubble(one["who"], one["words"])
        if not spoken:
            self._ideas()
        self._set_state(self.state, self._status_note)
        self._draw_note()
        self._draw_ask()

    def _at_home(self) -> bool:
        return hasattr(self, "talk") and bool(self.talk.winfo_exists())

    def _power(self) -> None:
        if self.agent.running:
            self.sleep()
        else:
            self.wake()

    def _send(self) -> None:
        if _he_did_it():
            return
        words = self.entry.get()
        self.entry.delete(0, "end")
        self.tell(words)

    def _set_state(self, state: str, words: str = "") -> None:
        self.state, self._status_note = state, words
        if not self._at_home():
            return
        self.picture.configure(image=look.dog_picture(state))
        self.status.configure(text=words or STATUS.get(state, ""))
        running = self.agent.running and state != "asleep"
        kind = dict(fg_color=look.STOP, hover_color=look.STOP_OVER) if running else dict(fg_color=DENIM, hover_color=look.DENIM_OVER)
        self.power.configure(text="Send him to sleep" if running else "Wake Doggo", state="disabled" if self.stopping and running else "normal", **kind)

    def _note(self, words: str, action: str = "", command: Optional[Callable[[], None]] = None) -> None:
        self._notice = (words, action, command)
        self._draw_note()

    _notice: Any = ("", "", None)

    def _draw_note(self) -> None:
        if not self._at_home():
            return
        words, action, command = self._notice
        for child in self.note.winfo_children():
            child.destroy()
        if not words:
            self.note.grid_forget()
            return
        look.text(self.note, words, 13, color=FUR_INK, wrap=270 if action else 390).grid(row=0, column=0, sticky="w", padx=14, pady=10)
        if action and command:
            look.button(self.note, action, command, width=110, border_color=FUR_INK, text_color=FUR_INK).grid(row=0, column=1, padx=(0, 12), pady=8)
        self.note.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

    def _ideas(self) -> None:
        self.ideas = ctk.CTkFrame(self.talk, fg_color="transparent")
        self.ideas.grid(row=0, column=0, sticky="ew", pady=(12, 0))
        look.text(self.ideas, "Try one of these", 13, color=SOFT).pack(anchor="w", pady=(0, 6))
        for idea in IDEAS:
            look.button(self.ideas, idea, lambda i=idea: self.tell(i), anchor="w").pack(anchor="w", pady=3)

    def _bubble(self, who: str, words: str, more: bool = False) -> None:
        last = self._bubbles[-1] if self._bubbles else None
        if last is not None and last["who"] == who:
            old = last["words"]
            if more:
                words = old + words
            # what was heard or said grows while it is being spoken; a typed request comes back once
            if words == old:
                return
            if words.startswith(old) or old.startswith(words):
                last["words"] = words
                if self._at_home() and last.get("label") is not None:
                    last["label"].configure(text=words)
                    self._to_end()
                return
        one: Dict[str, Any] = {"who": who, "words": words, "label": None, "frame": None}
        self._bubbles.append(one)
        while len(self._bubbles) > MAX_BUBBLES:
            gone = self._bubbles.pop(0)
            if gone["frame"] is not None and gone["frame"].winfo_exists():
                gone["frame"].destroy()
        if not self._at_home():
            return
        if getattr(self, "ideas", None) is not None and self.ideas.winfo_exists():
            self.ideas.destroy()
        mine = who == "you"
        frame = ctk.CTkFrame(self.talk, fg_color=MINE if mine else CARD, corner_radius=12, border_width=0 if mine else 1, border_color=LINE)
        label = look.text(frame, words, 14, wrap=300)
        label.pack(padx=13, pady=8)
        frame.grid(row=self.talk.grid_size()[1], column=0, sticky="e" if mine else "w", pady=4, padx=(48, 6) if mine else (0, 48))
        one.update(label=label, frame=frame)
        self._to_end()

    def _to_end(self) -> None:
        self.root.after(30, lambda: self._at_home() and self.talk.end())

    def _ask(self, words: str, detail: str) -> None:
        self._clear_ask()
        self._question = (words, detail)
        self._came_back = self.root.state() == "iconic"
        self._come_back()
        self.root.attributes("-topmost", True)  # in front, without taking the keyboard, until it is answered
        if self._at_home():
            self._draw_ask()
        else:
            self.show_home()

    def _draw_ask(self) -> None:
        """Right above the text box, not in the conversation: there, his next words pushed it out of sight."""
        if self._question is None:
            return
        words, detail = self._question
        self._set_state("ask")
        if self._ask_card is not None and self._ask_card.winfo_exists():
            self._ask_card.destroy()
        self._ask_card = box = ctk.CTkFrame(self.home, fg_color=FUR, corner_radius=12)
        look.text(box, "May I do this?", 14, True, FUR_INK).pack(anchor="w", padx=14, pady=(10, 0))
        look.text(box, _in_plain_words(words) if detail else words, 13, color=FUR_INK, wrap=370).pack(anchor="w", padx=14, pady=(2, 0))
        if detail and detail not in words:
            shown = ctk.CTkTextbox(box, height=min(150, 28 + 18 * (detail.count("\n") + len(detail) // 48)), font=ctk.CTkFont("Consolas", 12),
                                   fg_color=look.FIELD, text_color=INK, corner_radius=8)
            shown.insert("1.0", detail)
            shown.configure(state="disabled")
            shown.pack(fill="x", padx=14, pady=(8, 0))
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(anchor="w", padx=14, pady=12)
        look.button(row, "Yes, do it", lambda: self.answer(True), "main", height=36, width=110).pack(side="left")
        look.button(row, "No", lambda: self.answer(False), width=80, height=36, border_color=FUR_INK, text_color=FUR_INK).pack(side="left", padx=8)
        box.grid(row=3, column=0, sticky="ew", pady=(8, 0), padx=16)

    def _clear_ask(self) -> None:
        if self._question is not None:
            self._question, self._came_back = None, False
            self.root.attributes("-topmost", False)
        if self._ask_card is not None:
            if self._ask_card.winfo_exists():
                self._ask_card.destroy()
            self._ask_card = None

    # --- other pages ---
    def _subpage(self, title: str) -> look.Scroll:
        page = ctk.CTkFrame(self.root, fg_color="transparent")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        look.button(head, "‹ Back", self.show_home, width=78).pack(side="left")
        look.text(head, title, 20, True).pack(side="left", padx=14)
        body = look.Scroll(page)
        body.grid(row=1, column=0, sticky="nsew", padx=(16, 4), pady=(0, 8))
        self._show(page)
        return body

    def _section(self, body: Any, title: str, about: str = "") -> ctk.CTkFrame:
        box = look.card(body)
        box.pack(fill="x", pady=(0, 12), padx=(0, 6))
        inside = ctk.CTkFrame(box, fg_color="transparent")
        inside.pack(fill="x", padx=16, pady=14)
        look.text(inside, title, 16, True).pack(anchor="w")
        if about:
            look.text(inside, about, 13, color=SOFT, wrap=370).pack(anchor="w", pady=(2, 8))
        return inside

    def show_settings(self) -> None:
        body = self._subpage("Settings")
        if self.agent.running:
            tip = ctk.CTkFrame(body, fg_color=FUR, corner_radius=12)
            tip.pack(fill="x", pady=(0, 12), padx=(0, 6))
            look.text(tip, "Changes count from the next time he wakes up.", 13, color=FUR_INK, wrap=230).pack(side="left", padx=14, pady=10)
            look.button(tip, "Restart him", self._restart, width=110, border_color=FUR_INK, text_color=FUR_INK).pack(side="right", padx=12, pady=8)

        keys = self._section(body, "Gemini keys", "When one key's daily limit is used up, he goes on with the next. Up to 10.")
        self.key_list = ctk.CTkFrame(keys, fg_color="transparent")
        self.key_list.pack(fill="x")
        KeyField(keys, self, lambda _k: self._draw_keys(), "Add key").pack(fill="x", pady=(8, 0))
        look.button(keys, "Get a key from Google", lambda: webbrowser.open(KEY_PAGE), "quiet").pack(anchor="w", pady=(4, 0))
        self._draw_keys()

        talk = self._section(body, "Talking")
        TalkChoice(talk, self).pack(fill="x", pady=(8, 4))
        look.switch(talk, "Answer out loud as well", self.settings["speaker"], lambda on: self.change("speaker", on)).pack(anchor="w", pady=(8, 0))

        privacy = self._section(body, "Privacy", PRIVACY + " " + FREE_PLAN)
        HiddenWindows(privacy, self).pack(fill="x")
        look.text(privacy, "Only let him see one app", 13, True).pack(anchor="w", pady=(12, 0))
        only = look.field(privacy, "Leave empty for everything, or for example: Excel")
        if self.settings["private_app"]:
            only.insert(0, self.settings["private_app"])
        only.pack(fill="x", pady=(4, 0))
        only.bind("<KeyRelease>", lambda _e: self.change("private_app", only.get().strip()))

        work = self._section(body, "How he works")
        for words, name, options in (("When you ask for something", "mode", MODES), ("Ask me first about", "ask_before", ASK), ("Mouse", "mouse_speed", SPEEDS)):
            look.text(work, words, 13, True).pack(anchor="w", pady=(8, 4))
            look.choice(work, options, self.settings[name], lambda v, n=name: self.change(n, v)).pack(fill="x")
        for words, name in (("Think ahead about what you may ask next", "predict_next"), ("Look through the menus of an app that is new to him", "explore_apps"),
                            ("Put this window away when he wakes up", "step_aside")):
            look.switch(work, words, self.settings[name], lambda on, n=name: self.change(n, on)).pack(anchor="w", pady=(10, 0))

        looks = self._section(body, "Colours")
        look.choice(looks, THEMES, self.settings["theme"], self._theme).pack(fill="x", pady=(8, 0))

        more = self._section(body, "For the curious", "What he has learned and his logs stay in a folder on this PC. The logs hold pictures of your screen"
                             + (f" and are deleted after {LOG_DAYS} days." if is_installed() else "."))
        for words, command in (("Check the setup", self.check_setup), ("Show the log", self.show_log), ("Open his folder", self.open_folder),
                               ("Connect the browser", self.connect_browser), ("Make a desktop shortcut", self.make_shortcut),
                               ("Show the welcome again", lambda: self._show(Welcome(self.root, self)))):
            if words == "Make a desktop shortcut" and is_installed():
                continue  # the installer does that
            look.button(more, words, command, anchor="w").pack(fill="x", pady=3)
        self.answer_line = look.text(more, "", 13, color=SOFT, wrap=370)
        self.answer_line.pack(anchor="w", pady=(6, 0))
        look.text(body, f"{APP_NAME} {VERSION}", 12, color=SOFT).pack(anchor="w", pady=(0, 10))

    def _draw_keys(self) -> None:
        if not self.key_list.winfo_exists():
            return
        for child in self.key_list.winfo_children():
            child.destroy()
        saved = key_store.load_keys()
        for key in AppConfig.from_env().api_keys:
            row = ctk.CTkFrame(self.key_list, fg_color="transparent")
            row.pack(fill="x", pady=2)
            look.text(row, f"Key ending in {key[-4:]}" + ("" if key in saved else "  (from the .env file)"), 13).pack(side="left")
            if key in saved:
                look.button(row, "Remove", lambda k=key: self._remove_key(k), "quiet", width=70, height=28).pack(side="right")
            result = look.text(row, "", 12, color=SOFT)
            result.pack(side="right", padx=6)
            self.in_background(lambda k=key: key_store.check_key(k), lambda answer, r=result: self._key_checked(r, answer))
        if not self.key_list.winfo_children():
            look.text(self.key_list, "No key yet.", 13, color=SOFT).pack(anchor="w")

    @staticmethod
    def _key_checked(label: Any, answer: Any) -> None:
        if not label.winfo_exists() or isinstance(answer, Exception):
            return
        words = {"ok": "works", "busy": "used up for now", "wrong": "not accepted", "blocked": "blocked by Google", "offline": "can't check now",
                 "no_model": "missing a model"}[answer.status]
        label.configure(text=words, text_color=GOOD if answer.status == "ok" else SOFT if answer.status in ("busy", "offline") else BAD)

    def _remove_key(self, key: str) -> None:
        key_store.save_keys([k for k in key_store.load_keys() if k != key])
        self._draw_keys()

    def _restart(self) -> None:
        self.show_home()
        self.sleep(then=lambda: self.root.after(300, self.wake))

    def _theme(self, value: str) -> None:
        self.change("theme", value)
        ctk.set_appearance_mode(value)

    def show_help(self) -> None:
        body = self._subpage("Help")
        ways = self._section(body, "Asking him", "Say it the way you'd say it to a person: “open the invoice in my Downloads and tell me the total”. "
                                                "Add details whenever you like, also while he's working.")
        look.text(ways, TRICKS, 13, color=SOFT, wrap=370).pack(anchor="w")
        keys = self._section(body, "Keys")
        grid = ctk.CTkFrame(keys, fg_color="transparent")
        grid.pack(fill="x", pady=(8, 0))
        grid.columnconfigure(1, weight=1)
        for i, (key, what) in enumerate(KEYS):
            look.text(grid, key, 13, True).grid(row=i, column=0, sticky="nw", pady=3, padx=(0, 14))
            look.text(grid, what, 13, color=SOFT, wrap=230).grid(row=i, column=1, sticky="w", pady=3)
        safe = self._section(body, "You're in charge")
        for name, about in CONTROL:
            look.text(safe, name, 13, True).pack(anchor="w", pady=(6, 0))
            look.text(safe, about, 13, color=SOFT, wrap=370).pack(anchor="w")

    # --- for the curious ---
    def _answer_line(self, words: str) -> None:
        if getattr(self, "answer_line", None) is not None and self.answer_line.winfo_exists():
            self.answer_line.configure(text=words)

    def show_log(self) -> None:
        body = self._subpage("Log")
        look.button(body, "Copy it all", self._copy_log).pack(anchor="w", pady=(0, 4))
        look.text(body, "It contains what you asked him. Read it before you send it to anyone.", 12, color=SOFT, wrap=400).pack(anchor="w", pady=(0, 6))
        self.log_view = ctk.CTkTextbox(body, height=520, font=ctk.CTkFont("Consolas", 11), fg_color=look.FIELD, text_color=INK, wrap="word", corner_radius=10)
        self.log_view.pack(fill="both", expand=True, padx=(0, 6))
        self.log_view.configure(state="disabled")
        self._add_log("".join(self.agent.log) or "Nothing yet.\n")

    def _add_log(self, words: str) -> None:
        self.log_view.configure(state="normal")
        self.log_view.insert("end", words)
        self.log_view.configure(state="disabled")
        self.log_view.see("end")

    def _copy_log(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append("".join(self.agent.log))

    def check_setup(self) -> None:
        if self.agent.running:
            self._answer_line("Send him to sleep first.")
            return
        self.show_log()
        self.stopping = True  # its exit code is about the check, not about the dog
        try:
            self.agent.start(["--doctor"])
        except OSError as exc:
            self._add_log(f"{exc}\n")

    def open_folder(self) -> None:
        os.startfile(str(data_dir()))  # noqa: S606 - the person's own folder

    def connect_browser(self) -> None:
        self._answer_line("Opening a browser he can read directly…")

        def work() -> str:
            from browser_dom import BrowserDOMClient

            ok, words = BrowserDOMClient(start_extension_server=False).ensure_cdp_browser()
            return words if ok else f"That didn't work: {words}"

        self.in_background(work, lambda r: self._answer_line(str(r)))

    def make_shortcut(self) -> None:
        base = Path(__file__).resolve().parent
        starter, icon = base / "Start_Doggo.vbs", base / "assets" / "doggo_icon.ico"
        script = ("$d=[Environment]::GetFolderPath('Desktop');$s=(New-Object -COM WScript.Shell).CreateShortcut((Join-Path $d ($env:DOGGO_NAME+'.lnk')));"
                  "$s.TargetPath=$env:DOGGO_START;$s.WorkingDirectory=$env:DOGGO_BASE;$s.IconLocation=$env:DOGGO_ICON;$s.Save()")

        def work() -> str:
            env = {**os.environ, "DOGGO_NAME": APP_NAME, "DOGGO_START": str(starter), "DOGGO_BASE": str(base), "DOGGO_ICON": str(icon)}
            done = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return "The shortcut is on your desktop." if done.returncode == 0 else "Windows didn't let me make the shortcut."

        self.in_background(work, lambda r: self._answer_line(str(r)))

    def run(self) -> None:
        self.root.mainloop()


def _he_did_it() -> bool:
    """Was the key or click that is being handled made by the agent? He marks all of his (win_input.INPUT_TAG)."""
    return sys.platform == "win32" and (ctypes.windll.user32.GetMessageExtraInfo() & 0xFFFFFFFF) == (INPUT_TAG & 0xFFFFFFFF)


def _in_plain_words(words: str) -> str:
    """What he asks about, when the exact command, script or file is shown right below."""
    for start, plain in (("Shell:", "Run this command:"), ("Overwrite:", "Replace what is in this file:"), ("Python", "Run this script, which changes files:"),
                         ("Skill:", "Use something he learned, which runs this:")):
        if words.startswith(start):
            return plain
    return words


def _already_open() -> bool:
    """One window per data folder. If there is one, bring it to the front."""
    if sys.platform != "win32":
        return False
    import hashlib

    kernel32, user32 = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.windll.user32
    name = "Local\\Doggo-" + hashlib.sha256(str(data_dir()).lower().encode()).hexdigest()[:16]
    _already_open.mutex = kernel32.CreateMutexW(None, False, name)  # type: ignore[attr-defined]  # held until the program ends
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        if is_installed():
            _already_open.for_setup = kernel32.CreateMutexW(None, False, "DoggoIsOpen")  # type: ignore[attr-defined]  # the installer looks for it
        return False
    window = user32.FindWindowW("TkTopLevel", APP_NAME)
    if window:
        user32.ShowWindow(window, 9)  # SW_RESTORE
        user32.SetForegroundWindow(window)
    return True


def main() -> None:
    if _already_open():
        return
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Doggo.App")
    DoggoApp().run()


if __name__ == "__main__":
    main()
