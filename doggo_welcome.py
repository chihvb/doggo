"""The first start: who he is, a Gemini key, how to talk to him, what he sees, how to stop him."""

from __future__ import annotations

import webbrowser
from typing import Any, List, Optional

import customtkinter as ctk

import doggo_look as look
import key_store
from doggo_look import DENIM, FUR, FUR_INK, BAD, BLUE_INK, GOOD, INK, LINE, SOFT

KEY_PAGE = "https://aistudio.google.com/apikey"
WIDTH = 392  # of the text


class KeyField(ctk.CTkFrame):
    """Paste a key, see at once whether it works. `on_saved(keys)` is called when one was accepted and stored."""

    def __init__(self, master: Any, app: Any, on_saved: Any, label: str = "Save key") -> None:
        super().__init__(master, fg_color="transparent")
        self.app, self.on_saved, self.pending = app, on_saved, ""
        self.columnconfigure(0, weight=1)
        self.entry = look.field(self, "Paste your Gemini key here", show="•")
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", lambda _e: self.check())
        self.entry.bind("<<Paste>>", lambda _e: self.after(60, self.check))
        self.paste_button = look.button(self, "Paste", self.paste, width=72, height=38)
        self.paste_button.grid(row=0, column=1, padx=(8, 0))
        self.result = look.text(self, "", 13, wrap=WIDTH)
        self.save_button = look.button(self, label, self.check, "main", height=36)
        self.anyway = look.button(self, "Save it anyway", self._save, "plain")

    def paste(self) -> None:
        try:
            words = self.clipboard_get()
        except Exception:  # noqa: BLE001 - empty, or a picture
            words = ""
        self.entry.delete(0, "end")
        self.entry.insert(0, key_store.clean_key(words))
        self.check()

    def check(self) -> None:
        key = key_store.clean_key(self.entry.get())
        self.anyway.grid_forget()
        if not key:
            self._tell("Copy a key first, then paste it here.", SOFT)
            return
        if key in key_store.load_keys():
            self._tell("You already added this key.", SOFT)
            return
        self.pending = key
        self._tell("Checking with Google…", SOFT)
        self.app.in_background(lambda: key_store.check_key(key), lambda answer: self._answered(key, answer))

    def _answered(self, key: str, answer: Any) -> None:
        if not self.winfo_exists() or key != self.pending:
            return
        if isinstance(answer, Exception):
            answer = key_store.KeyCheck("offline", "The check didn't work. Try again.")
        if answer.usable:
            self._save(answer.message)
        else:
            self._tell(answer.message, BAD)
            if answer.status in ("offline", "no_model"):
                self.anyway.grid(row=2, column=0, sticky="w", pady=(8, 0))

    def _save(self, words: str = "Saved. I couldn't check it yet.") -> None:
        try:
            keys = key_store.save_keys(key_store.load_keys() + [self.pending])
        except OSError:
            self._tell("I couldn't store the key on this PC. Is the disk full, or the folder locked?", BAD)
            return
        if self.pending not in keys:
            self._tell(f"There is room for {key_store.MAX_KEYS} keys. Remove one first.", BAD)
            return
        self.pending = ""
        self.anyway.grid_forget()
        self.entry.delete(0, "end")
        self._tell(words, GOOD)
        self.on_saved(keys)

    def _tell(self, words: str, color: Any) -> None:
        self.result.configure(text=words, text_color=color)
        self.result.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))


class MicTest(ctk.CTkFrame):
    """A bar that moves when the microphone hears something. Nothing is recorded or sent."""

    def __init__(self, master: Any, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app, self.stream, self.level = app, None, 0.0
        self.columnconfigure(1, weight=1)
        self.toggle = look.button(self, "Test it", self.flip, width=84)
        self.toggle.grid(row=0, column=0)
        self.bar = ctk.CTkProgressBar(self, height=10, progress_color=GOOD, fg_color=LINE)
        self.bar.set(0)
        self.bar.grid(row=0, column=1, sticky="ew", padx=(12, 0))
        self.words = look.text(self, "", 12, color=SOFT, wrap=WIDTH - 40)
        self.words.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.bind("<Destroy>", lambda _e: self.close())

    def flip(self) -> None:
        if self.stream is not None:
            self.close()
            return
        try:
            import numpy as np
            import sounddevice as sd

            from audio_io import find_microphone

            def heard(data: Any, *_: Any) -> None:
                self.level = min(1.0, float(np.abs(data.astype("float32")).mean()) / 1800.0)

            self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16", device=find_microphone(self.app.settings["microphone"]),
                                         callback=heard)
            self.stream.start()
        except Exception:  # noqa: BLE001
            self.stream = None
            self.words.configure(text="I can't open this microphone. Is it plugged in, and does Windows let desktop apps use it?", text_color=BAD)
            return
        self.toggle.configure(text="Stop test")
        self.words.configure(text="Say something. The bar moves when I can hear you.", text_color=SOFT)
        self._move_bar()

    def _move_bar(self) -> None:
        if self.stream is None or not self.winfo_exists():
            return
        self.bar.set(max(self.level, self.bar.get() * 0.8))
        self.after(60, self._move_bar)

    def close(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.toggle.configure(text="Test it")
            self.bar.set(0)
            self.words.configure(text="")
        except Exception:  # noqa: BLE001 - the page is already gone
            pass


TALK = {
    "open": ("Just talk", "He listens whenever he's awake."),
    "hold": ("Hold F8 to talk", "He only hears you while you hold the key."),
    "type": ("Type only", "The microphone stays off."),
}


class TalkChoice(ctk.CTkFrame):
    """How to talk to him, and with which microphone."""

    def __init__(self, master: Any, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.columnconfigure(0, weight=1)
        self.value = ctk.StringVar(value=app.settings["talk"])
        for i, (key, (name, about)) in enumerate(TALK.items()):
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.grid(row=i, column=0, sticky="ew", pady=(0, 8))
            radio = ctk.CTkRadioButton(row, text=name, value=key, variable=self.value, command=self.changed, font=look.font(14, True), text_color=INK,
                                       fg_color=DENIM, border_color=SOFT, radiobutton_width=20, radiobutton_height=20)
            radio.pack(anchor="w")
            look.text(row, about, 13, color=SOFT, wrap=WIDTH - 60).pack(anchor="w", padx=(28, 0))
        from audio_io import list_microphones

        names = list_microphones()
        self.mic = ctk.CTkFrame(self, fg_color="transparent")
        self.mic.columnconfigure(0, weight=1)
        look.text(self.mic, "Microphone", 13, True).grid(row=0, column=0, sticky="w", pady=(4, 4))
        if names:
            picked = app.settings["microphone"] if app.settings["microphone"] in names else ""
            options = {"": "The one Windows uses", **{n: n for n in names if n}}
            look.choice(self.mic, options, picked, self.pick).grid(row=1, column=0, sticky="ew")
            self.test: Optional[MicTest] = MicTest(self.mic, app)
            self.test.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        else:
            self.test = None
            look.text(self.mic, "I can't find a microphone. You can type to him, and plug one in later.", 13, color=SOFT, wrap=WIDTH - 40).grid(row=1, column=0, sticky="w")
        self.changed()

    def pick(self, name: str) -> None:
        self.app.change("microphone", name)
        if self.test is not None:
            self.test.close()

    def changed(self) -> None:
        self.app.change("talk", self.value.get())
        if self.value.get() == "type":
            if self.test is not None:
                self.test.close()
            self.mic.grid_forget()
        else:
            self.mic.grid(row=9, column=0, sticky="ew")


PRIVACY = ("While Doggo is awake, he looks at your screen. Pictures of it, and your voice when the microphone is on, go to Google's Gemini "
           "to work out what to do.")
FREE_PLAN = "On Google's free plan, Google may use them to improve its products, and people there may read them. Don't show him anything confidential."
CONTROL = (
    ("Stop him", "Press Esc twice. He drops everything at once. Ctrl+Alt+Esc closes him."),
    ("Make him wait", "Move the mouse or type. He goes on when you've been still for 3 seconds."),
    ("He asks first", "Before he deletes, pays, sends or overwrites something. He can miss one, so watch him with anything important."),
)


class Welcome(ctk.CTkFrame):
    PAGES = ("hello", "key", "talk", "privacy", "control")

    def __init__(self, master: Any, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app, self.at = app, 0
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.picture = ctk.CTkLabel(self, text="", height=170)
        self.picture.grid(row=0, column=0, pady=(20, 6))
        self.body = look.Scroll(self)
        self.body.grid(row=1, column=0, sticky="nsew", padx=(20, 8))
        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.grid(row=2, column=0, sticky="ew", padx=28, pady=(10, 22))
        foot.columnconfigure(1, weight=1)
        self.back = look.button(foot, "Back", lambda: self.go(-1), "quiet", width=72)
        self.back.grid(row=0, column=0)
        self.where = look.text(foot, "", 12, color=SOFT)
        self.where.grid(row=0, column=1)
        self.next = look.button(foot, "Next", lambda: self.go(1), "main", width=150)
        self.next.grid(row=0, column=2)
        self.show()

    def go(self, step: int) -> None:
        if self.at + step >= len(self.PAGES):
            self.app.change("welcomed", True)
            self.app.show_home()
            self.app.wake()
            return
        self.at = max(0, self.at + step)
        self.show()

    def show(self) -> None:
        page = self.PAGES[self.at]
        for child in self.body.winfo_children():
            child.destroy()
        self.picture.configure(image=look.dog_picture(page, 240 if page == "hello" else 160))
        self.back.configure(state="normal" if self.at else "disabled", text="Back" if self.at else "")
        self.where.configure(text=f"Step {self.at} of {len(self.PAGES) - 1}" if self.at else "")
        self.next.configure(text={"hello": "Set him up", "control": "Wake Doggo"}.get(page, "Next"), state="normal")
        getattr(self, "_" + page)()
        self.body.top()

    def _title(self, words: str, about: str = "") -> None:
        look.text(self.body, words, 23, True, wrap=WIDTH).pack(anchor="w", pady=(6, 6))
        if about:
            look.text(self.body, about, 14, color=SOFT, wrap=WIDTH).pack(anchor="w", pady=(0, 14))

    def _hello(self) -> None:
        self._title("Meet Doggo", "He lives on your desktop and does things on your PC when you ask: open apps, fill in forms, sort files, look things up.")
        look.text(self.body, "Setting him up takes about two minutes. You need a Google account, for a free Gemini key.", 14, color=SOFT, wrap=WIDTH).pack(anchor="w")

    def _key(self) -> None:
        self._title("Give him a Gemini key", "Doggo thinks with Google's Gemini. Your own key connects him to it.")
        have = self.app.key_count()
        steps = ctk.CTkFrame(self.body, fg_color="transparent")
        steps.pack(fill="x", pady=(0, 12))
        steps.columnconfigure(1, weight=1)
        for i, words in enumerate(("Open Google AI Studio and sign in.", "Choose “Create API key” and copy the key.", "Paste it here."), 1):
            look.text(steps, f"{i}.", 14, True, color=BLUE_INK, width=22).grid(row=i, column=0, sticky="w", pady=2)
            look.text(steps, words, 14).grid(row=i, column=1, sticky="w", pady=2)
        look.button(self.body, "Open Google AI Studio", lambda: webbrowser.open(KEY_PAGE)).pack(anchor="w", pady=(0, 12))
        KeyField(self.body, self.app, lambda _keys: self.next.configure(state="normal")).pack(fill="x", padx=(0, 10))
        if have:
            look.text(self.body, "He already has a key, so you can go on." if have == 1 else f"He already has {have} keys, so you can go on.", 13, color=GOOD, wrap=WIDTH).pack(anchor="w", pady=(8, 0))
        else:
            self.next.configure(state="disabled")
        look.text(self.body, "The key stays on this PC, encrypted for your Windows account. It is only ever sent to Google. The free plan has daily limits; "
                  "you can add more keys later in Settings.", 12, color=SOFT, wrap=WIDTH).pack(anchor="w", pady=(12, 8))

    def _talk(self) -> None:
        self._title("How do you want to talk to him?", "You can always type to him as well.")
        TalkChoice(self.body, self.app).pack(fill="x", padx=(0, 10))

    def _privacy(self) -> None:
        self._title("What he can see", PRIVACY)
        note = ctk.CTkFrame(self.body, fg_color=FUR, corner_radius=10)
        note.pack(fill="x", padx=(0, 10), pady=(0, 16))
        look.text(note, FREE_PLAN, 13, color=FUR_INK, wrap=WIDTH - 40).pack(anchor="w", padx=14, pady=10)
        HiddenWindows(self.body, self.app).pack(fill="x", padx=(0, 10))

    def _control(self) -> None:
        self._title("You're always in charge")
        for name, about in CONTROL:
            look.text(self.body, name, 14, True).pack(anchor="w", pady=(4, 0))
            look.text(self.body, about, 13, color=SOFT, wrap=WIDTH).pack(anchor="w", pady=(0, 8))


class HiddenWindows(ctk.CTkFrame):
    def __init__(self, master: Any, app: Any) -> None:
        super().__init__(master, fg_color="transparent")
        self.app = app
        look.text(self, "Windows to hide from him", 13, True).pack(anchor="w")
        look.text(self, "A window with one of these words in its title is blacked out in the pictures. Put a comma between them.", 13, color=SOFT,
                  wrap=WIDTH - 20).pack(anchor="w", pady=(0, 6))
        self.entry = look.field(self, "1Password, WhatsApp, my bank")
        self.entry.insert(0, ", ".join(self.words(app.settings["exclude_apps"])))
        self.entry.pack(fill="x")
        for when in ("<FocusOut>", "<Return>", "<KeyRelease>"):
            self.entry.bind(when, lambda _e: app.change("exclude_apps", ",".join(self.words(self.entry.get()))))

    @staticmethod
    def words(value: str) -> List[str]:
        return [w.strip() for w in (value or "").split(",") if w.strip()]
