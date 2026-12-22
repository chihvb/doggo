"""A small simulated desktop for the plan tests: windows made of named controls, and rules for what each action changes.

It takes the place of the Windows bridge below the real safety gate, so the driver, gate, runner and loop are the real ones."""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from schemas import ActionType, BoundingBox, ScreenSnapshot, UIElement, WindowInfo  # noqa: E402


def controls(*specs):
    """'Button:OK' or 'Edit:Name=Bob' or 'TabItem:Home*' (selected)."""
    out = []
    for i, s in enumerate(specs, start=1):
        role, _, rest = s.partition(":")
        name, _, value = rest.partition("=")
        sel = name.endswith("*")
        out.append(UIElement(id=i, name=name.rstrip("*"), control_type=role, value=value, is_selected=True if sel else None,
                             bbox=BoundingBox(left=100 + 10 * i, top=100 + 22 * i, right=190 + 10 * i, bottom=120 + 22 * i)))
    return out


class FakeApp:
    """`screens`: name -> dict(title=, controls=[...], modal=). `rules`: (screen, action key) -> next screen or callable(app).

    Action keys: 'click Name', 'keys ctrl+s', 'type Name', 'launch x', 'enter Name' (typed with Enter)."""

    dry_run, execution_mode, browser_dom, human_guard = False, "drive", None, None

    def __init__(self, screens, rules, start, lag=0, process="demo.exe"):
        self.screens, self.rules, self.now, self.process = screens, rules, start, process
        self.lag, self.pending = lag, None  # `lag`: looks before a change shows
        self.did, self.fields, self.focus = [], {}, None
        self.boxes = {}  # tick boxes: name -> on
        self.exclude_apps = []
        self.looks = 0

    # what the gate and the driver call
    def quick_look(self):
        self.looks += 1
        if self.pending is not None:
            self.pending[1] -= 1
            if self.pending[1] < 0:
                self.now, self.pending = self.pending[0], None
        s = self.screens[self.now]
        els = controls(*s["controls"])
        for e in els:
            if e.control_type == "CheckBox":
                e.is_selected = self.boxes.get(e.name, bool(e.is_selected))
            elif e.control_type == "ListItem":
                e.is_selected = self.focus == e.name
        for e in els:
            if (self.now, e.name) in self.fields:
                e.value = self.fields[(self.now, e.name)]
        state = f"{self.now}|{sorted(self.fields.items())}|{sorted(self.boxes.items())}|{self.focus if any(e.control_type == 'ListItem' for e in els) else ''}"
        return ScreenSnapshot(
            timestamp=0.0, window_title=s["title"], process_name=self.process, modal_dialog_title=s.get("modal", ""), width=1920, height=1080,
            elements=els, dom_hash=str(hash(state)), surface_kind=s.get("surface", "desktop_uia"),
            open_windows=[WindowInfo(hwnd=s.get("hwnd", 7), title=s["title"])], clean_jpeg_bytes=b"jpeg", som_jpeg_bytes=b"jpeg")

    def capture_snapshot(self, *_a, **_k):
        return self.quick_look(), 0.0

    def wait_for_change(self, *_a):
        return True, 1.0

    def browser_tabs(self):
        return None

    def focused_field(self):
        return None

    def _go(self, key):
        nxt = self.rules.get((self.now, key), self.rules.get(("*", key)))
        if callable(nxt):
            nxt = nxt(self)
        if nxt:
            if self.lag:
                self.pending = [nxt, self.lag]
            else:
                self.now = nxt
        return nxt

    def execute(self, d, snap):
        el = snap.get_element(d.target_element_id)
        name = el.name if el is not None else (d.target_label or "")
        if d.action in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            self.did.append(f"click {name}")
            self.focus = name
            if el is not None and el.control_type == "CheckBox":
                self.boxes[name] = not el.is_selected
            self._go(("open " if d.action == ActionType.DOUBLE_CLICK else "click ") + name)
            return True, f"click [{name}]."
        if d.action == ActionType.TYPE:
            target = name if el is not None else self.focus
            self.did.append(f"type {target}: {d.text}")
            self.fields[(self.now, target)] = d.text or ""
            self._go(f"{'enter' if d.press_enter else 'type'} {target}")
            return True, f"Typed {len(d.text or '')} chars. Field now holds '{(d.text or '')[:60]}'."
        if d.action == ActionType.HOTKEY:
            self.did.append("keys " + "+".join(d.hotkey))
            self._go("keys " + "+".join(d.hotkey))
            return True, "Pressed."
        if d.action == ActionType.LAUNCH_APP:
            self.did.append(f"launch {d.app_or_url}")
            self._go(f"launch {d.app_or_url}")
            return True, "Launched."
        self.did.append(d.action.value)
        return True, "ok"


def quick_model(worked=0.0, pick=None):
    """decision-2 as a fake: rates every question `worked`, and picks the option whose text contains `pick`."""
    asked = []

    def create_decision(blocks, questions):
        asked.append((blocks[0]["text"], questions))
        out = {}
        for k, q in questions.items():
            if q["type"] == "noul":
                out[k] = {"noul": worked(q["instructions"]) if callable(worked) else worked}
            else:
                hit = next((o for o, text in q["criteria"].items() if pick and pick in text), "none")
                out[k] = {"choice": hit, "confidence": 0.9}
        return out, 1.0, 1

    return SimpleNamespace(create_decision=create_decision, _img_block=lambda *_a, **_k: {"type": "image"}, asked=asked, close=lambda: None)


def make_driver(app, d2=None, **kw):
    from decision2_driver import Decision2Driver

    kw = {"max_steps": 12, "trajectory_log_dir": "", "enable_memory": False, "enable_omniparser": False, "programs": True, **kw}
    drv = Decision2Driver(bridge=app, api_key="x", **kw)
    drv.decision2 = d2 or quick_model()
    drv._reflect_on_stall = lambda *a, **k: None
    drv._generate_first = lambda *a, **k: None  # no model is ever really asked in the tests
    drv._call_openrouter_schema = lambda *a, **k: None
    return drv


EDITOR = {
    "main": {"title": "Untitled - Demo Editor", "controls": ["MenuItem:File", "MenuItem:Edit", "MenuItem:View", "Edit:Text area", "Button:Bold", "Button:Send"]},
    "file": {"title": "Untitled - Demo Editor", "controls": [
        "MenuItem:File", "MenuItem:Edit", "MenuItem:View", "Edit:Text area", "Button:Bold", "Button:Send", "MenuItem:Save as...", "MenuItem:Export", "MenuItem:Print"]},
    "export": {"title": "Untitled - Demo Editor", "controls": ["MenuItem:File", "MenuItem:Export", "MenuItem:As picture", "MenuItem:As page"]},
    "save": {"title": "Save as", "modal": "Save as", "controls": ["Edit:File name", "Button:Save", "Button:Cancel"]},
    "replace": {"title": "Confirm Save As", "modal": "Confirm Save As", "controls": ["Button:Yes", "Button:No"]},
    "saved": {"title": "note.txt - Demo Editor", "controls": ["MenuItem:File", "MenuItem:Edit", "MenuItem:View", "Edit:Text area", "Button:Bold", "Button:Send"]},
}
EDITOR_RULES = {
    ("main", "click File"): "file", ("file", "keys esc"): "main", ("file", "click Save as..."): "save", ("file", "click Export"): "export",
    ("export", "keys esc"): "file", ("save", "enter File name"): "saved", ("save", "click Cancel"): "main", ("save", "click Save"): "saved",
    ("*", "launch demo.exe"): "main",
}


def editor(**kw):
    return FakeApp(EDITOR, dict(EDITOR_RULES), kw.pop("start", "main"), **kw)
