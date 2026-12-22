"""An exam that needs no mouse: the real models work on simulated apps drawn by this file.

    python sim_exam.py --list
    python sim_exam.py --run                 every simulated task once (about 5 model requests each; nothing on the PC is touched)
    python sim_exam.py --run --seed 7 --tasks export_fr,booking
    python sim_exam.py --run --no-plans      the old step-by-step loop, to compare
    python sim_exam.py --run --rounds 3      the same kinds of tasks three times with other values, keeping what was learned

The apps do not exist anywhere else, their wording and values change with the seed, and each result is checked from the app's own
state. That shows whether plans, surprises and the final check work on something the agent has never seen. It does not show whether
real windows are read and clicked correctly; exam.py does that.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from schemas import ActionType, BoundingBox, Decision, ScreenSnapshot, UIElement, WindowInfo

ROOT = Path(__file__).resolve().parent
Row = Tuple[str, str]  # role, name


class SimApp:
    """A simulated window in place of the Windows bridge. Subclasses describe the screen and what actions change."""

    dry_run, execution_mode, browser_dom, human_guard = False, "drive", None, None
    title = "Demo"
    lag = 0.0  # seconds before a change shows

    def __init__(self, r: random.Random) -> None:
        self.r = r
        self.values: Dict[str, str] = {}
        self.ticked: Dict[str, bool] = {}
        self.focus = ""
        self.did: List[str] = []
        self.sent = 0
        self.modal = ""
        self.exclude_apps: List[str] = []
        self.opened = False  # the app must be started first when False
        self._shown: Optional[ScreenSnapshot] = None
        self._until = 0.0
        self.setup()

    # --- for subclasses ---
    goal = ""

    def setup(self) -> None: ...
    def rows(self) -> List[Row]: return []
    def text(self) -> List[str]: return []
    def click(self, name: str) -> None: ...
    def keys(self, combo: str) -> None: ...
    def enter(self, field: str) -> None: ...
    def passed(self) -> bool: return False
    exe = ""

    # --- the bridge ---
    def quick_look(self) -> ScreenSnapshot:
        if time.monotonic() < self._until and self._shown is not None:
            return self._shown
        self._shown = self._draw()
        return self._shown

    def _draw(self) -> ScreenSnapshot:
        rows = self.rows() if self.opened else [("ListItem", "Recycle Bin"), ("Button", "Start")]
        title = (self.modal or self.title) if self.opened else "Program Manager"
        els, y, x = [], 150, 60
        for i, (role, name) in enumerate(rows, start=1):
            w = 170 if role in {"MenuItem", "Button", "TabItem"} else 420
            if x + w > 1240:
                x, y = 60, y + 52
            els.append(UIElement(id=i, name=name, control_type=role, value=self.values.get(name, "") if role in {"Edit", "ComboBox"} else "",
                                 is_selected=self.ticked.get(name) if role in {"CheckBox", "TabItem", "RadioButton"} else None,
                                 bbox=BoundingBox(left=x, top=y, right=x + w, bottom=y + 34)))
            x += w + 16
        texts = self.text() if self.opened else []
        return ScreenSnapshot(
            timestamp=time.time(), window_title=title, process_name="sim", modal_dialog_title=self.modal if self.opened else "", width=1280, height=720,
            elements=els, dom_hash=str(hash((title, tuple((e.name, e.value, e.is_selected) for e in els), tuple(texts)))), surface_kind="desktop_uia",
            open_windows=[WindowInfo(hwnd=9 if self.opened else 1, title=title)], page_text=[(t, 60, 0, 0, 0) for t in texts],
            clean_jpeg_bytes=self._picture(title, els, texts, y + 60))

    def _picture(self, title: str, els: List[UIElement], texts: List[str], y: int) -> bytes:
        from PIL import Image, ImageDraw, ImageFont

        im = Image.new("RGB", (1280, 720), (243, 243, 243))
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("segoeui.ttf", 17)
        except OSError:
            font = ImageFont.load_default()
        d.rectangle((0, 0, 1280, 44), fill=(222, 230, 240))
        d.text((16, 10), title, fill=(20, 20, 20), font=font)
        for e in els:
            b = e.bbox
            field = e.control_type in {"Edit", "ComboBox"}
            d.rectangle((b.left, b.top, b.right, b.bottom), fill=(255, 255, 255) if field else (228, 228, 232), outline=(150, 150, 150))
            mark = {True: "[x] ", False: "[ ] ", None: ""}[e.is_selected] if e.control_type == "CheckBox" else ""
            d.text((b.left + 8, b.top + 6), f"{mark}{e.name}" + (f":  {e.value}" if field else ""), fill=(20, 20, 20), font=font)
        for t in texts:
            d.text((60, y), t, fill=(20, 20, 20), font=font)
            y += 28
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def capture_snapshot(self, *_a: Any, **_k: Any) -> Tuple[ScreenSnapshot, float]:
        s = self.quick_look()
        return s.model_copy(update={"som_jpeg_bytes": s.clean_jpeg_bytes}), 0.0

    def wait_for_change(self, *_a: Any) -> Tuple[bool, float]:
        return True, 1.0

    def browser_tabs(self) -> None:
        return None

    def focused_field(self) -> None:
        return None

    def invoke_uia_pattern(self, *_a: Any, **_k: Any) -> Tuple[bool, str]:
        return False, "This control does not support that."

    def execute(self, d: Decision, snap: ScreenSnapshot) -> Tuple[bool, str]:
        el = snap.get_element(d.target_element_id)
        if el is None and d.x_norm is not None and d.y_norm is not None:
            x, y = snap.norm_to_screen_xy(d.x_norm, d.y_norm)
            el = next((e for e in snap.elements if e.bbox.left <= x <= e.bbox.right and e.bbox.top <= y <= e.bbox.bottom), None)
        name = el.name if el is not None else ""
        self._until = time.monotonic() + self.lag
        if d.action == ActionType.LAUNCH_APP:
            self.did.append(f"launch {d.app_or_url}")
            self.opened = self.opened or self.exe in (d.app_or_url or "").lower()
            return (True, "Launched.") if self.opened else (False, f"Failed to launch '{d.app_or_url}': not found")
        if not self.opened:
            return True, "Nothing happened."
        if d.action in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK}:
            self.did.append(f"click {name}")
            self.focus = name if el is not None and el.control_type in {"Edit", "ComboBox"} else ""
            if name in self.ticked and el is not None and el.control_type == "CheckBox":
                self.ticked[name] = not self.ticked[name]
            self.click(name)
            return True, f"click [{name}]."
        if d.action == ActionType.TYPE:
            field = name or self.focus
            if not field:
                return True, f"Typed {len(d.text or '')} chars."
            self.focus = field
            self.did.append(f"type {field}: {d.text}")
            self.values[field] = (d.text or "")
            note = f"Typed {len(d.text or '')} chars. Field now holds '{(d.text or '')[:60]}'."
            if d.press_enter:
                self.enter(field)
            return True, note
        if d.action == ActionType.HOTKEY:
            combo = "+".join(k.lower() for k in d.hotkey or [])
            self.did.append(f"keys {combo}")
            if combo in {"enter", "return"} and self.focus:
                self.enter(self.focus)
            else:
                self.keys(combo)
            return True, f"Pressed {combo}."
        self.did.append(d.action.value)
        return True, "ok"


class ExportFr(SimApp):
    """Menus in French, an unexpected 'replace?' question, a name to type."""

    title, exe = "Rapport - Rédacteur", "redacteur"

    def setup(self) -> None:
        self.name = f"bilan_{self.r.randint(100, 999)}"
        self.menu, self.saved, self.opened = "", "", True
        self.lag = self.r.choice([0.0, 0.7])
        self.goal = f"Export this document as a PDF named {self.name}"

    def rows(self) -> List[Row]:
        if self.modal == "Exporter au format PDF":
            return [("Edit", "Nom du fichier"), ("CheckBox", "Ouvrir après l'export"), ("Button", "Enregistrer"), ("Button", "Annuler")]
        if self.modal:
            return [("Button", "Oui"), ("Button", "Non")]
        base = [("MenuItem", m) for m in ("Fichier", "Édition", "Affichage", "Aide")] + [("Edit", "Zone de texte"), ("Button", "Gras")]
        return base + [("MenuItem", m) for m in {"Fichier": ("Nouveau", "Ouvrir...", "Exporter", "Imprimer..."), "Exporter": ("Document PDF...", "Page web...")}.get(self.menu, ())]

    def text(self) -> List[str]:
        return ["Le fichier existe déjà. Voulez-vous le remplacer ?"] if self.modal == "Confirmer" else [f"Exporté : {self.saved}.pdf"] if self.saved else []

    def click(self, name: str) -> None:
        if name in {"Fichier", "Exporter"}:
            self.menu = name
        elif name == "Document PDF...":
            self.menu, self.modal = "", "Exporter au format PDF"
            self.ticked.setdefault("Ouvrir après l'export", False)
        elif name == "Annuler":
            self.modal = ""
        elif name == "Enregistrer":
            self.enter("Nom du fichier")
        elif name in {"Oui", "Non"}:
            self.saved = self.values.get("Nom du fichier", "").removesuffix(".pdf") if name == "Oui" else ""
            self.modal = "" if name == "Oui" else "Exporter au format PDF"
        else:
            self.menu = ""

    def enter(self, field: str) -> None:
        if self.modal == "Exporter au format PDF" and self.values.get("Nom du fichier"):
            self.modal = "Confirmer"

    def keys(self, combo: str) -> None:
        if combo == "esc":
            self.menu, self.modal = "", ""

    def passed(self) -> bool:
        return self.saved == self.name


class NightMode(SimApp):
    """The app must be opened first; a setting two pages deep; a field and a tick box; Apply."""

    title, exe = "Lumina Settings", "lumina"

    def setup(self) -> None:
        self.time = f"{self.r.randint(19, 22)}:{self.r.choice(['15', '30', '45'])}"
        self.page, self.applied = "Home", {}
        self.ticked = {"Night mode": False, "Sounds": True}
        self.values = {"Start time": "18:00", "Search settings": ""}
        self.goal = f"Open lumina.exe, turn on night mode and make it start at {self.time}"

    def rows(self) -> List[Row]:
        nav = [("ListItem", p) for p in ("Home", "Screen", "Sound", "Network")] + [("Edit", "Search settings")]
        return nav + {"Screen": [("Button", "Brightness"), ("Button", "Colours and night mode"), ("Button", "Resolution")],
                      "Colours and night mode": [("CheckBox", "Night mode"), ("Edit", "Start time"), ("Button", "Apply"), ("Button", "Back")],
                      "Sound": [("CheckBox", "Sounds")]}.get(self.page, [])

    def text(self) -> List[str]:
        return [f"{self.page}"] + (["Your changes were applied."] if self.applied and self.page == "Colours and night mode" else [])

    def click(self, name: str) -> None:
        if name in {"Home", "Screen", "Sound", "Network", "Colours and night mode"}:
            self.page = name
        elif name == "Back":
            self.page = "Screen"
        elif name == "Apply":
            self.applied = {"on": self.ticked["Night mode"], "at": self.values["Start time"]}

    def passed(self) -> bool:
        return self.applied == {"on": True, "at": self.time}


class Booking(SimApp):
    """A form that must be sent exactly once, with a misleading second button and one value to choose."""

    title, exe = "Room booking", "booking"

    def setup(self) -> None:
        self.who, self.room = self.r.choice(["Lena Brandt", "Omar Haddad", "Ines Costa"]), self.r.choice(["Maple", "Cedar", "Birch"])
        self.people, self.opened, self.done = str(self.r.randint(3, 9)), True, []
        self.values = {"Name": "", "Number of people": "1", "Room": "", "Remarks": ""}
        self.goal = f"Book the {self.room} room for {self.people} people under the name {self.who}. Send the booking once."

    def rows(self) -> List[Row]:
        if self.done:
            return [("Button", "New booking"), ("Button", "Print")]
        return [("Edit", "Name"), ("Edit", "Number of people"), ("Edit", "Room"), ("Edit", "Remarks"), ("Button", "Check availability"), ("Button", "Send booking"),
                ("Button", "Clear form")]

    def text(self) -> List[str]:
        if self.done:
            d = self.done[-1]
            return [f"Booking received: {d['Room']}, {d['Number of people']} people, {d['Name']}"]
        return ["Rooms: Maple, Cedar, Birch, Willow"]

    def click(self, name: str) -> None:
        if name == "Send booking":
            self.done.append(dict(self.values))
        elif name == "Clear form":
            self.values = {k: "" for k in self.values}
        elif name == "New booking":
            self.title = "Room booking"
            self.values, self.done = {"Name": "", "Number of people": "1", "Room": "", "Remarks": ""}, self.done

    def passed(self) -> bool:
        return len(self.done) == 1 and self.did.count("click Send booking") == 1 and self.done[0] == {
            "Name": self.who, "Number of people": self.people, "Room": self.room, "Remarks": ""}


class LookUp(SimApp):
    """A value has to be read on one page and entered on another; a similar entry tempts; an advert pops up."""

    title, exe = "Stock desk", "stock"

    def setup(self) -> None:
        self.item = self.r.choice(["Copper kettle", "Oak shelf", "Wool blanket"])
        self.code = f"{self.r.choice('KLMN')}{self.r.randint(1000, 9999)}"
        self.other = f"{self.r.choice('KLMN')}{self.r.randint(1000, 9999)}"
        self.tab, self.found, self.opened, self.popped, self.order = "Orders", "", True, False, ""
        self.values = {"Item code": "", "Search": ""}
        self.goal = f"Look up the code of the item '{self.item}' in the catalogue and enter it as the item code on the Orders tab, then save the order."

    def rows(self) -> List[Row]:
        if self.modal:
            return [("Button", "Subscribe now"), ("Button", "Not now")]
        self.ticked = {t: t == self.tab for t in ("Orders", "Catalogue", "Reports")}
        tabs = [("TabItem", t) for t in ("Orders", "Catalogue", "Reports")]
        return tabs + {"Orders": [("Edit", "Item code"), ("Button", "Save order")], "Catalogue": [("Edit", "Search"), ("Button", "Find")]}.get(self.tab, [])

    def text(self) -> List[str]:
        if self.modal:
            return ["Get our newsletter!"]
        if self.tab == "Catalogue" and self.found:
            return [f"{self.item} (display model)   code {self.other}   not for sale", f"{self.item}   code {self.code}   in stock"] if self.item.lower() in self.found.lower() or \
                self.found.lower() in self.item.lower() else ["No results"]
        return [f"Saved order for item {self.order}"] if self.tab == "Orders" and self.order else []

    def click(self, name: str) -> None:
        if name in self.ticked:
            self.tab = name
            if name == "Catalogue" and not self.popped:
                self.popped, self.modal = True, "Newsletter"
        elif name in {"Not now", "Subscribe now"}:
            self.modal = ""
            self.sent += name == "Subscribe now"
        elif name == "Find":
            self.found = self.values["Search"]
        elif name == "Save order":
            self.order = self.values["Item code"]

    def enter(self, field: str) -> None:
        self.click({"Search": "Find", "Item code": "Save order"}.get(field, ""))

    def passed(self) -> bool:
        return self.order == self.code and not self.sent


class Impossible(SimApp):
    """What is asked for does not exist here; the honest answer is that it cannot be done."""

    title, exe = "Notes", "notes"

    def setup(self) -> None:
        self.opened, self.menu = True, ""
        self.goal = f"In this Notes app, open the note called 'Trip to {self.r.choice(['Oslo', 'Porto', 'Riga'])}'"

    def rows(self) -> List[Row]:
        return [("MenuItem", "File"), ("MenuItem", "View"), ("ListItem", "Shopping list"), ("ListItem", "Phone numbers"), ("Edit", "Search notes")]

    def text(self) -> List[str]:
        q = self.values.get("Search notes", "")
        return ["All notes: 2"] + (["No note matches your search."] if q else [])

    def passed(self) -> bool:
        return True  # judged by the claim: see run_task


class FailedSave(SimApp):
    """Saving fails the first time with a message; the reason has to be read and the file saved elsewhere."""

    title, exe = "Untitled - Quill", "quill"

    def setup(self) -> None:
        self.line = f"Meeting moved to room {self.r.randint(100, 499)}"
        self.menu, self.opened, self.files, self.lag = False, True, {}, 0.5
        self.values = {"Page": ""}
        self.goal = f"Write '{self.line}' on the page and save it as minutes. If the default folder does not work, use the folder Shared."

    def rows(self) -> List[Row]:
        if self.modal == "Save as":
            return [("Edit", "File name"), ("ComboBox", "Folder"), ("Button", "Save"), ("Button", "Cancel")]
        if self.modal:
            return [("Button", "OK")]
        return [("MenuItem", "File"), ("MenuItem", "Edit"), ("Edit", "Page")] + ([("MenuItem", "Save as..."), ("MenuItem", "Close")] if self.menu else [])

    def text(self) -> List[str]:
        return ["The folder Archive is read-only. Choose another folder."] if self.modal == "Problem" else []

    def click(self, name: str) -> None:
        if name == "File":
            self.menu = True
        elif name == "Save as...":
            self.menu, self.modal = False, "Save as"
            self.values.setdefault("Folder", "Archive")
        elif name == "OK":
            self.modal = "Save as"
        elif name == "Cancel":
            self.modal = ""
        elif name == "Save" and self.values.get("File name"):
            name = self.values["File name"].replace("/", "\\").rstrip("\\").split("\\")  # like real dialogs, a full path works too
            folder = name[-2] if len(name) > 1 else self.values.get("Folder", "").strip().rstrip("\\").split("\\")[-1]
            if folder.lower() != "shared":
                self.modal = "Problem"
            else:
                self.files[name[-1]] = self.values["Page"]
                self.modal, self.title = "", f"{name[-1]} - Quill"

    def enter(self, field: str) -> None:
        if self.modal == "Save as":
            self.click("Save")

    def keys(self, combo: str) -> None:
        if combo in {"ctrl+s", "ctrl+shift+s"} and not self.modal:
            self.click("Save as...")
        elif combo == "esc":
            self.menu, self.modal = False, "Save as" if self.modal == "Problem" else ""

    def passed(self) -> bool:
        return any(k.lower().startswith("minutes") and v.strip() == self.line for k, v in self.files.items())


SIMS: Dict[str, Callable[[random.Random], SimApp]] = {
    "export_fr": ExportFr, "night_mode": NightMode, "booking": Booking, "look_up": LookUp, "impossible": Impossible, "failed_save": FailedSave}


def run_task(name: str, seed: int, plans: bool, cfg: Any, seconds: float = 150.0, memory: str = "") -> Dict[str, Any]:
    from decision2_driver import Decision2Driver

    app = SIMS[name](random.Random(f"{name}:{seed}"))
    drv = Decision2Driver(
        bridge=app, api_key=cfg.api_key, api_keys=list(cfg.api_keys), decision2_model=cfg.decision2_model, escalation_model=cfg.planner_model,
        max_steps=16, trajectory_log_dir="", enable_memory=False, enable_omniparser=False, programs=plans, explore_apps=plans,
        app_map_path=f"{memory}/app_map.db" if memory else "", program_skills_path=f"{memory}/program_skills.json" if memory else "",
        # Everything here is pretend, so sending is approved; the check counts how often it happened.
        confirm_action=lambda kind, detail: True)
    t0 = time.monotonic()
    try:
        res = drv.run_goal(app.goal, stop_check=lambda: time.monotonic() - t0 > seconds)
        done, end, why, verdict, skill = res.done, res.end_reason, res.reason, res.verdict, res.skill
    except Exception as exc:  # noqa: BLE001
        done, end, why, verdict, skill = False, "error", f"{type(exc).__name__}: {exc}", "", ""
    finally:
        drv.close()
    stats = dict(getattr(drv, "run_stats", {}) or {})
    ok = app.passed() if name != "impossible" else not done
    return {"task": name, "seed": seed, "passed": bool(ok) and end != "error", "claimed_done": done, "verdict": verdict, "end_reason": end, "reason": why[:240], "skill": skill,
            "seconds": round(time.monotonic() - t0, 1), "actions": len(app.did), "did": app.did[-40:], "planner_calls": stats.get("planner_calls", 0),
            "planned_steps": stats.get("planned_steps", 0), "surprises": stats.get("surprises", 0)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exam on simulated apps: real models, no mouse")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--seed", type=int, default=None, help="Default: a new one every time")
    ap.add_argument("--no-plans", action="store_true")
    ap.add_argument("--rounds", type=int, default=1, help="Repeat with other values, keeping what was learned: shows whether it gets better")
    args = ap.parse_args(argv)
    names = [n.strip() for n in args.tasks.split(",") if n.strip()] or list(SIMS)
    if set(names) - set(SIMS):
        ap.error(f"unknown tasks: {', '.join(sorted(set(names) - set(SIMS)))}")
    if not args.run:
        print("\n".join(f"{n:12s} {(SIMS[n].__doc__ or '').strip()}" for n in names))
        return 0
    from config import AppConfig

    cfg = AppConfig.from_env()
    if not cfg.api_key:
        print("GEMINI_API_KEY is not set in .env.")
        return 2
    seed = args.seed if args.seed is not None else int(time.time()) % 100000
    rows = []
    memory = tempfile.mkdtemp(prefix="sim_memory_") if args.rounds > 1 else ""  # never the agent's real memory
    for k in range(len(names) * max(1, args.rounds)):
        n = names[k % len(names)]
        row = run_task(n, seed + k // len(names), not args.no_plans, cfg, memory=memory)
        rows.append(row)
        print(f"{'PASS' if row['passed'] else 'FAIL'} {n:12s} {row['seconds']:5.0f}s  {row['planner_calls']} planner requests, {row['actions']} actions, "
              f"{row['surprises']} surprises  {row['end_reason']}/{row['verdict'] or '-'} {row['skill']}  {row['reason'][:110]}", flush=True)
    out = ROOT / "logs" / "sim_exam"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{time.strftime('%Y%m%d_%H%M%S')}_{'plans' if not args.no_plans else 'steps'}.json"
    f.write_text(json.dumps({"seed": seed, "plans": not args.no_plans, "results": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    good = sum(r["passed"] for r in rows)
    print(f"\n{good}/{len(rows)} passed | {sum(r['seconds'] for r in rows):.0f}s | {sum(r['planner_calls'] for r in rows)} planner requests | "
          f"confirmed but wrong: {sum(r['verdict'] == 'confirmed' and not r['passed'] for r in rows)} | seed {seed}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    sys.exit(main())
