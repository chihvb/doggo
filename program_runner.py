"""Carries out a plan (plan_program) on the live screen and checks every step itself.

No planner is asked here. A step finds its control by name on the screen as it is now; if several could be meant, decision-2
picks one. After the step the expected result is looked for, and the run goes on the moment it is there. When it does not come,
decision-2 is asked one question, "did that work?". Anything else is a surprise: the run stops there and says exactly what was
different, so the planner can plan again from that point.

Every action still goes through the driver's own safety gate. Nothing irreversible is done as part of a longer plan: the run
stops in front of it, and only a plan that starts with it (made after a fresh look) may do it.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from browser_dom import is_chromium_window
from plan_program import FILE_ACTIONS, OPEN_ACTIONS, Found, ProgramStep, describe, find_target, fold, target_names
from safety_gate import _COMMIT_RE, classify_click, classify_hotkey, commit_label, page_traps
from schemas import ActionType, Decision, SafetyTier, ScreenSnapshot, UIElement, snapshots_differ

logger = logging.getLogger(__name__)

# How long a result may take before it counts as missing. The run goes on as soon as it shows, so these cost time only when
# something is wrong.
PATIENCE = {"launch_app": 10.0, "focus_window": 2.0, "click": 4.0, "double_click": 6.0, "see_click": 4.0, "right_click": 2.0,
            "hotkey": 3.0, "type": 2.0, "scroll": 1.5, "wait": 8.0, "write_file": 1.0, "run_python": 1.0}
APPEAR = 2.5  # seconds for a control of the next step to show up
# Planners like to call these irreversible; saving over a file asks again in a dialog of its own, which the gate knows.
_PLAIN_SAVE_RE = re.compile(r"^\W*(?:save|save as|apply|export|ok|next|back|close|enregistrer|enregistrer sous|appliquer|exporter|suivant|retour|fermer)\W*$",
                            re.IGNORECASE)
_BASKET_RE = re.compile(r"basket|cart|\bbag\b|panier", re.IGNORECASE)


_BOXES = {"CheckBox", "RadioButton", "Switch", "ToggleButton"}


@dataclass
class StepRecord:
    """What really happened in one step: the raw material for learning."""

    step: ProgramStep
    ok: bool  # carried out, and nothing contradicted the plan
    note: str = ""
    label: str = ""  # the control that was used
    role: str = ""
    changed: bool = False
    proven: bool = False  # the expected result was seen
    before: Optional[ScreenSnapshot] = None
    after: Optional[ScreenSnapshot] = None
    seconds: float = 0.0
    source: str = "program"
    unexpected: str = ""  # it did something, but not what the plan said it would: the plan was wrong, not the control
    skipped: bool = False
    special: bool = False  # made with a tool that only fits this one screen: teaches no method
    state: str = ""  # what a tick box or switch is after the step


@dataclass
class ProgramRun:
    records: List[StepRecord] = field(default_factory=list)
    surprise: str = ""  # what was different from the plan; "" when every step went as planned
    held_back: str = ""  # the irreversible step the run stopped in front of
    interrupted: str = ""  # "stop", "pause", "user", "halt"
    left: List[ProgramStep] = field(default_factory=list)
    snap: Optional[ScreenSnapshot] = None  # the last look
    snap_at: float = 0.0
    d2_calls: int = 0

    @property
    def finished(self) -> bool:
        return not (self.surprise or self.held_back or self.interrupted)

    @property
    def done_steps(self) -> int:
        return sum(1 for r in self.records if r.ok and not r.skipped)


def check_expect(expect: str, snap: ScreenSnapshot) -> Tuple[bool, str]:
    """expectation_met with alternatives: 'window:Enregistrer sous | Save as'."""
    from decision2_driver import expectation_met

    kind, sep, want = (expect or "").strip().partition(":")
    if not sep or kind.strip().lower() not in {"window", "shows", "gone", "value", "file"}:
        kind, want = "shows", (expect or "").strip()
    kind = kind.strip().lower()
    parts = target_names(want) if kind in {"window", "shows", "gone"} else [want]
    results = [expectation_met(f"{kind}:{p}", snap) for p in parts or [want]]
    if kind == "gone":
        return all(ok for ok, _ in results), next((s for ok, s in results if not ok), "")
    return any(ok for ok, _ in results), results[0][1]


def box_state(expect: str, el: Optional[UIElement]) -> Optional[bool]:
    """Is this box or switch already as the step wants it? None when the step does not say, or the control has no state."""
    from decision2_driver import state_wanted

    if el is None or el.is_selected is None or el.control_type not in _BOXES:
        return None
    kind, _, want = (expect or "").partition(":")
    name, _, value = want.partition("=")
    state = state_wanted(value) if kind.strip().lower() == "value" else None
    if state is None or fold(name) not in fold(el.short_label()):
        return None
    return bool(el.is_selected) == state


def is_final(step: ProgramStep, el: Optional[UIElement], snap: ScreenSnapshot) -> bool:
    """Sending, paying, publishing, deleting...: judged by the plan's own mark and by the control's real name."""
    if step.irreversible and not _PLAIN_SAVE_RE.search((el.short_label() if el is not None else step.target) or ""):
        return True
    if step.do in {"click", "double_click", "see_click"}:
        label = el.short_label() if el is not None else step.target
        if classify_click(label, snap)[0] != SafetyTier.SAFE:
            return True
        return bool(len(label) <= 60 and _COMMIT_RE.search(label) and not _BASKET_RE.search(label)
                    and (el is None or el.control_type in {"Button", "SplitButton", "MenuItem", "Hyperlink"}))
    if step.do == "hotkey":
        return classify_hotkey(step.keys, snap)[0] != SafetyTier.SAFE
    if step.do == "type" and step.press_enter:
        lbl = commit_label(Decision(action=ActionType.TYPE, text=step.text, press_enter=True, target_element_id=el.id if el else None), snap)
        return bool(lbl) and not _BASKET_RE.search(lbl)
    return False


class ProgramRunner:
    def __init__(self, drv: Any, goal: str, app_map: Any = None, tab_guard: Any = None,
                 on_record: Optional[Callable[[StepRecord], None]] = None) -> None:
        self.drv, self.goal, self.map, self.guard, self.on_record = drv, goal, app_map, tab_guard, on_record
        self.failed: Counter = Counter()  # (window, step) that did not work in this run
        self._d2_calls = 0

    # --- looking ---
    def look(self) -> ScreenSnapshot:
        snap = self.drv._look()
        browser = self._is_browser(snap)
        if browser and self.guard is not None:
            self.guard.hide_user_tabs(snap)
        self.drv.bridge.page_traps = page_traps(snap, self.goal) if browser else {}
        self.drv.bridge.note_page(snap)
        return snap

    @staticmethod
    def _is_browser(snap: ScreenSnapshot) -> bool:
        t = snap.window_title or ""
        return is_chromium_window(t) or "firefox" in t.lower()

    def _interrupted(self) -> str:
        d = self.drv
        if d.bridge.halt:
            return "halt"
        if d._stop_check is not None and d._stop_check():
            return "stop"
        pause = getattr(d, "_pause_check", None)
        if pause is not None and pause():
            return "pause"
        steers = getattr(d, "_steers", None)
        return "user" if steers is not None and not steers.empty() else ""

    # --- the two questions decision-2 answers ---
    def _ask(self, facts: str, snap: ScreenSnapshot, questions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        self._d2_calls += 1
        blocks: List[Dict[str, Any]] = [{"type": "text", "text": facts}]
        img = snap.clean_jpeg_bytes or snap.som_jpeg_bytes
        if img:
            blocks.append(self.drv.decision2._img_block(img, resolution="medium"))
        try:
            answers, _, _ = self.drv.decision2.create_decision(blocks, questions)
            return answers if isinstance(answers, dict) else {}
        except Exception as exc:  # noqa: BLE001 - out of reach: the planner decides instead
            logger.warning("Quick check unavailable (%s).", str(exc)[:100])
            return {}

    def which(self, step: ProgramStep, options: Sequence[UIElement], snap: ScreenSnapshot) -> Optional[UIElement]:
        """Which of these controls does the step mean? None when decision-2 is not sure."""
        crit = {}
        for e in options:
            x, y = snap.screen_xy_to_norm(*e.bbox.center)
            state = f", holds {e.value[:30]!r}" if e.value and e.value != e.short_label() else ""
            crit[f"c{e.id}"] = f"{e.control_type} '{e.short_label()[:60]}' at ({x},{y}) of 1000{state}"
        crit["none"] = "None of these controls is the one the step means."
        ans = self._ask(
            f"GOAL: {self.goal[:600]}\nWINDOW: {snap.window_title}\nNEXT STEP: {describe(step)} (control type: {step.role or 'any'})\n", snap,
            {"control": {"type": "choice", "instructions": "Which control on this screen does NEXT STEP mean?", "criteria": crit}},
        ).get("control") or {}
        pick, conf = str(ans.get("choice", "none")), float(ans.get("confidence", 0.0) or 0.0)
        logger.info("Which control for %s: %s (%.2f)", describe(step), pick, conf)
        return next((e for e in options if pick == f"c{e.id}"), None) if conf >= 0.5 else None

    def worked(self, step: ProgramStep, seen: str, nxt: Optional[ProgramStep], snap: ScreenSnapshot) -> bool:
        """The expected sign did not appear. Did the step work all the same (another wording, another language)?"""
        questions = {"worked": {"type": "noul", "instructions": "Judging by the picture, did STEP have its intended result?"}}
        if nxt is not None:
            questions["ready"] = {"type": "noul", "instructions": "Can NEXT be done on this screen right now, with nothing in between?"}
        ans = self._ask(
            f"GOAL: {self.goal[:600]}\nWINDOW: {snap.window_title}\nSTEP (just done): {describe(step)}\nEXPECTED: {step.expect or 'nothing special'}\n"
            f"SEEN INSTEAD: {seen}\nNEXT: {describe(nxt) if nxt is not None else 'nothing, the plan ends here'}\n", snap, questions)
        ps = [float((ans.get(q) or {}).get("noul", 0.0) or 0.0) for q in questions]
        logger.info("Did %s work: %s", describe(step), ", ".join(f"{p:.2f}" for p in ps))
        return min(ps) >= 0.75

    # --- one plan ---
    def run(self, steps: Sequence[ProgramStep], snap: ScreenSnapshot, source: str = "program") -> ProgramRun:
        out = ProgramRun(snap=snap, snap_at=time.monotonic())
        self._d2_calls = 0
        planned_hash = snap.dom_hash
        known = self._place(snap)  # window and dialog the plan knows about
        steps = list(steps)
        acted = False
        led: set = set()  # steps the app map has already shown the way to
        i = 0
        while i < len(steps):
            st = steps[i]
            out.left = steps[i:]
            out.interrupted = self._interrupted()
            if out.interrupted:
                break
            if i and time.monotonic() - out.snap_at > 0.35:
                self._saw(out, self.look())
            snap = out.snap
            if st.only_if and not self._soon(st.only_if, out, 0.8):
                self._keep(out, StepRecord(st, True, f"not needed ({st.only_if[:40]} is not so)", skipped=True, before=snap, after=snap, source=source))
                i += 1
                continue
            snap = out.snap
            found = Found()
            if st.do not in FILE_ACTIONS | OPEN_ACTIONS | {"hotkey", "wait", "scroll", "see_click"} and (st.target or st.element_id is not None):
                found, detour = self._locate(st, out, snap.dom_hash == planned_hash, id(st) not in led)
                snap = out.snap
                if detour and len(steps) < 40:  # the app map knows the way to this control: go there first, checked like any step
                    led.add(id(st))
                    # Something on the learned way may not come up this time (a notice, a menu that is open already): then it is left out.
                    steps[i:i] = [w if n == 0 or w.only_if or not w.target else w.model_copy(update={"only_if": f"shows:{w.target}"})
                                  for n, w in enumerate(detour)]
                    continue
                if found.element is None:
                    out.surprise = f"no control {st.target!r} on this screen ({self._names(snap)})"
                    self._keep(out, StepRecord(st, False, out.surprise, before=snap, after=snap, source=source))
                    break
                known = self._place(snap)  # the plan's own control is here, so this is the screen it meant
            elif i and self._place(snap) != known and st.do not in OPEN_ACTIONS | FILE_ACTIONS | {"wait"}:
                # Keys and text go to whatever is in front, so a window or dialog nobody planned for must be looked at first.
                if not self.worked(steps[i - 1], f"now in front: {snap.modal_dialog_title or snap.window_title}", st, snap):
                    out.surprise = f"an unplanned window is in front: {(snap.modal_dialog_title or snap.window_title)[:60]!r}"
                    break
                known = self._place(snap)
            if st.do == "click" and box_state(st.expect, found.element):  # clicking would turn it the wrong way
                self._keep(out, StepRecord(st, True, f"{found.element.short_label()[:40]!r} was already so", skipped=True, proven=True, before=snap, after=snap,
                                           source=source, label=found.element.short_label(), role=found.element.control_type))
                i += 1
                continue
            if acted and is_final(st, found.element, snap):
                out.held_back = describe(st)
                break
            key = (snap.window_title, describe(st), found.element.id if found.element is not None else 0)
            if self.failed[key] >= 2:
                out.surprise = f"{describe(st)} already failed twice on this screen; it needs another way"
                break
            last = out.records[-1] if out.records else None
            if found.element is None and st.do in {"hotkey", "type"} and last is not None and last.before is not None and self._place(last.before) != self._place(out.snap):
                self._quiet(out)  # keys sent to a window or folder that is still opening get lost
            rec = self._do(st, found.element, out, steps[i + 1] if i + 1 < len(steps) else None, source)
            acted = acted or not rec.skipped
            self._keep(out, rec)
            if not rec.ok:
                self.failed[key] += 1
                out.surprise = rec.note
                break
            i += 1
            out.left = steps[i:]
            if rec.unexpected:
                out.surprise = rec.unexpected
                out.left = steps[i - 1:]
                break
            dialog = self._new_dialog(rec, steps[i] if i < len(steps) else None)
            if dialog:  # the step 'worked', but the app has something to say about it: an error, a question
                out.surprise = f"after {describe(st)} the dialog {dialog} opened"
                out.left = steps[i - 1:]
                break
            if rec.proven or st.do in OPEN_ACTIONS:
                known = self._place(out.snap)
        out.d2_calls = self._d2_calls
        return out

    def _new_dialog(self, rec: StepRecord, nxt: Optional[ProgramStep]) -> str:
        """A dialog that opened with this step and that the plan does not speak of, with its text. '' when there is none."""
        now = rec.after
        title = (now.modal_dialog_title or "").strip() if now is not None else ""
        if not title or rec.before is None or title == (rec.before.modal_dialog_title or "").strip():
            return ""
        kind, _, want = rec.step.expect.partition(":")
        if rec.step.expect and (not rec.proven or (kind.strip().lower() != "gone" and any(fold(w) and fold(w) in fold(title) for w in target_names(want)))):
            return ""  # planned, or already judged by decision-2 or the next control
        if nxt is not None and ((nxt.target and find_target(nxt, now).element is not None) or (nxt.only_if and check_expect(nxt.only_if, now)[0])):
            return ""
        says = self.says(now)
        return f"{title[:60]!r}" + (f" ({says})" if says else "")

    @staticmethod
    def says(snap: ScreenSnapshot, limit: int = 180) -> str:
        """The running text of the screen, without its buttons and fields."""
        lines = [e.name for e in snap.elements if e.control_type == "Text"] + [t[0] for t in (snap.page_text or []) if t]
        return " ".join(dict.fromkeys(" ".join(x.split()) for x in lines if x and x.strip()))[:limit]

    def _keep(self, out: ProgramRun, rec: StepRecord) -> None:
        out.records.append(rec)
        if self.on_record is not None:
            self.on_record(rec)

    @staticmethod
    def _place(snap: ScreenSnapshot) -> Tuple[str, str]:
        # An unsaved-changes mark or a counter in the title is not another window.
        return re.sub(r"[*•●]|\(\d+\)|\d+", "", snap.window_title or "").strip().lower(), (snap.modal_dialog_title or "").strip().lower()

    @staticmethod
    def _names(snap: ScreenSnapshot) -> str:
        return f"window {snap.window_title[:40]!r} shows: " + ", ".join(e.short_label()[:24] for e in snap.elements[:14]) if snap.elements else \
            f"window {snap.window_title[:40]!r} lists no controls"

    def _saw(self, out: ProgramRun, snap: ScreenSnapshot) -> ScreenSnapshot:
        out.snap, out.snap_at = snap, time.monotonic()
        return snap

    def _soon(self, expect: str, out: ProgramRun, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while True:
            if check_expect(expect, out.snap)[0]:
                return True
            if time.monotonic() >= end or self._interrupted():
                return False
            time.sleep(0.1)
            self._saw(out, self.look())

    def _quiet(self, out: ProgramRun, limit: float = 1.2) -> None:
        """Wait until the screen looks the same twice in a row."""
        end = time.monotonic() + limit
        while time.monotonic() < end and not self._interrupted():
            old = out.snap.dom_hash
            time.sleep(0.15)
            if self._saw(out, self.look()).dom_hash == old:
                return

    def _locate(self, st: ProgramStep, out: ProgramRun, same_screen: bool, ask_map: bool = True) -> Tuple[Found, List[ProgramStep]]:
        """Find the step's control, giving a new screen a moment to show it. Second value: steps that lead to it (app map)."""
        start = time.monotonic()
        end = start + APPEAR
        tried_map = not ask_map
        while True:
            f = find_target(st, out.snap, same_screen)
            # Something merely similar must wait: the right control may be on the screen that is still opening.
            if f.element is not None or (f.options and (f.same_name or time.monotonic() - start >= APPEAR / 2)):
                break
            if not tried_map and self.map is not None:
                tried_map = True
                way = self.map.route_to(out.snap, target_names(st.target))
                if way:
                    logger.warning("App map: %s is reached by %s.", st.target, " -> ".join(describe(w) for w in way))
                    return Found(), way
            if time.monotonic() >= end or self._interrupted():
                return f, []
            time.sleep(0.12)
            self._saw(out, self.look())
            same_screen = False
        if f.element is None and f.options:
            pick = self.which(st, f.options, out.snap)
            return Found(pick, how=f.how), []
        return f, []

    # --- one step ---
    def _do(self, st: ProgramStep, el: Optional[UIElement], out: ProgramRun, nxt: Optional[ProgramStep], source: str) -> StepRecord:
        from decision2_driver import EscalatedAction

        t0 = time.monotonic()
        before = out.snap
        rec = StepRecord(st, True, before=before, after=before, source=source,
                         label=el.short_label() if el is not None else "", role=el.control_type if el is not None else "")
        if st.do == "wait":
            ok, note = True, "waited"
            if not st.expect:
                self.drv._nap(0.8)
        elif st.do in {"scroll", "right_click"}:
            up = (st.target or "").strip().lower() in {"up", "haut", "top"}
            ok, note = self.drv.bridge.execute(
                Decision(action=ActionType.SCROLL, scroll_delta=600 if up else -600, safety_tier=SafetyTier.SAFE, reason="plan") if st.do == "scroll"
                else Decision(action=ActionType.RIGHT_CLICK, target_element_id=el.id if el else None, target_label=rec.label,
                              safety_tier=SafetyTier.SAFE, reason="plan"), before)
        else:
            act = EscalatedAction(
                action={"see_click": "ground_click"}.get(st.do, st.do), reason="plan", element_id=el.id if el is not None else None,
                target_name=el.short_label() if el is not None else "", text=st.text, clear_first=st.clear_first, press_enter=st.press_enter,
                keys=list(st.keys), app_or_url=st.app if st.do == "launch_app" else "", window_title=st.app if st.do == "focus_window" else "",
                file_path=st.path, ground_target=st.target if st.do == "see_click" else "")
            ok, _, note = self.drv._to_decision_and_exec(act, before)
            self.drv._run_actions.append((act, bool(ok)))
        rec.note = str(note or "")
        if not ok:
            rec.ok = False
            self._after(rec, out, t0)
            return rec
        wrong = self._typed_wrong(st, rec.note)
        if wrong:
            rec.ok, rec.note = False, wrong
            self._after(rec, out, t0)
            return rec
        seen = self._settle(st, rec, out, nxt)
        if seen and st.do == "click" and rec.role in {"ListItem", "DataItem"} and st.expect.strip().lower().startswith("window:"):
            item = find_target(st, out.snap).element
            opens = st.model_copy(update={"do": "double_click"})
            if item is not None and item.is_selected and not self._interrupted() and not is_final(opens, item, out.snap):
                # The click only selected it, as in Explorer; the step wanted it open.
                ok, _, more = self.drv._to_decision_and_exec(act.model_copy(update={"action": "double_click", "element_id": item.id}), out.snap)
                if ok:
                    st = rec.step = opens
                    rec.note += f" That only selected it, so: {more}"
                    seen = self._settle(st, rec, out, nxt)
        stray = self.guard.observe() if self.guard is not None and st.do not in FILE_ACTIONS and self._is_browser(out.snap) else ""
        if stray:
            rec.ok, rec.note = False, "WRONG TAB " + stray
            if stray.startswith("stuck"):
                self.drv.bridge.halt, self.drv.bridge.halt_reason = "safety_stop", "Stopped: " + stray
        elif st.expect and not rec.proven and (seen or not rec.changed and st.do in {"click", "double_click", "see_click"}):
            # The next step's own control being there now, and not before, says as much as the expected sign would.
            nxt_there = nxt is not None and bool(nxt.target) and find_target(nxt, out.snap).element is not None and (
                find_target(nxt, before).element is None)
            selected = bool(el is not None and el.is_selected and st.do == "click" and not rec.changed)  # e.g. the tab that is open already
            if not nxt_there and not (selected and not seen) and not (
                    (rec.changed or not seen) and self.worked(st, seen or "nothing changed", nxt, out.snap)):
                said = f"{describe(st)} was done" + (f", but {st.expect!r} did not come true: {seen}" if seen else "")
                if rec.changed or selected:
                    rec.unexpected = said + ("; it was selected already" if selected else "")
                else:
                    rec.ok, rec.note = False, said + "; nothing changed on the screen"
        rec.seconds = round(time.monotonic() - t0, 2)
        rec.after = out.snap
        if el is not None and el.control_type in _BOXES and el.is_selected is not None:
            box = find_target(st, out.snap).element
            if box is not None and box.is_selected is not None:
                rec.state = "now ticked" if box.is_selected else "now not ticked"
        return rec

    def _after(self, rec: StepRecord, out: ProgramRun, t0: float) -> None:
        """A failed step may still have changed something; the planner must see the screen as it is now."""
        after = self._saw(out, self.look())
        rec.changed, rec.after = snapshots_differ(rec.before, after), after
        rec.seconds = round(time.monotonic() - t0, 2)

    @staticmethod
    def _typed_wrong(st: ProgramStep, note: str) -> str:
        """The field says what it holds after typing: compare letters and digits (fields reformat dates and phone numbers)."""
        m = re.search(r"Field now holds '(.*)'\.", note, re.DOTALL)
        if st.do != "type" or m is None or not st.text:
            return ""
        want, have = (re.sub(r"\W", "", t).casefold() for t in (st.text, m.group(1)))
        if not want or want[:40] in have or (len(m.group(1)) >= 60 and have[:40] and have[:40] in want):
            return ""
        return f"typed {st.text[:40]!r}, but the field holds {m.group(1)[:40]!r}"

    def _settle(self, st: ProgramStep, rec: StepRecord, out: ProgramRun, nxt: Optional[ProgramStep] = None) -> str:
        """Wait for the step's result, no longer than needed. Returns what is seen instead when it does not come."""
        before = rec.before
        if st.do in FILE_ACTIONS:
            rec.changed = True
            if st.expect.strip().lower().startswith("file:"):
                rec.proven = Path(st.expect.split(":", 1)[1].strip()).is_file()
                return "" if rec.proven else "file is missing"
            if not st.expect:
                return ""
        guess = ""
        if not st.expect and self.map is not None:
            guess = self.map.usual_result(before, st, rec.label)  # only used to notice sooner that the step is through
        expect = st.expect or guess
        already = bool(expect) and check_expect(expect, before)[0]  # it was true before the step, so seeing it now says nothing
        if (not expect or already) and hasattr(self.drv.bridge, "wait_for_change"):
            # Typing shows at once; anything else gets a moment to open and stop moving.
            self.drv.bridge.wait_for_change(*((0.12, 0.04, 0.03) if st.do == "type" and not st.press_enter else (0.45, 0.045, 0.06)))
        # A button or Enter normally shows something. If it has not yet, the app may only be slow: planning on the old screen costs more.
        shows = (st.do in {"click", "double_click"} and rec.role not in {"Edit", "ComboBox", "Document"}) or (st.do == "type" and st.press_enter)
        end = time.monotonic() + (PATIENCE.get(st.do, 3.0) + (3.0 if st.press_enter else 0.0) if st.expect else 1.0 if guess or shows else 0.0)
        shown_by = min(end, time.monotonic() + (1.0 if shows else 0.0))
        still_since, last = time.monotonic(), before.dom_hash
        calm = 2.5 if st.do in OPEN_ACTIONS or self._is_browser(before) else 1.2  # a screen this long still is not going to bring the sign
        while True:
            now = self._saw(out, self.look())
            if now.dom_hash != last:
                still_since, last = time.monotonic(), now.dom_hash
            rec.changed = rec.changed or snapshots_differ(before, now)
            if not expect:
                if rec.changed or time.monotonic() >= end or self._interrupted():
                    return ""
                time.sleep(0.1)
                continue
            met, seen = check_expect(expect, now)
            if met and (not already or rec.changed or time.monotonic() >= shown_by or self._interrupted()):
                rec.proven = bool(st.expect) and not already and "not checked" not in seen
                return ""
            opening = st.do in OPEN_ACTIONS and self._place(now) == self._place(before)  # nothing new in front yet: a program can take long to start
            if not met and (time.monotonic() >= end or self._interrupted() or (rec.changed and not opening and time.monotonic() - still_since >= calm)):
                return seen
            if not met and rec.changed and nxt is not None and nxt.target and find_target(nxt, now).element is not None and (
                    find_target(nxt, before).element is None):
                return seen  # the next step's control has appeared: that is what this step was for
            time.sleep(0.1)
