"""The three upgrade phases of 2026-12-22: the "done" checklist, progress counting, plans with expected
results, route memory, skills, and pausing for the user. Everything here runs offline."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from goal_contract import Check, Contract, expand_range, file_signature, goal_files, safe_arith  # noqa: E402


def _workbook(path, d8=None, formulas=False, totals=True):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Item", "Quantity", "Price", "Total"])
    rows = [(6, 189), (5, 117), (16, 66)]
    for i, (q, p) in enumerate(rows, start=2):
        ws.append([f"Item {i - 1}", q, p, (f"=B{i}*C{i}" if formulas else q * p) if totals else None])
    if d8 is not None:
        ws["D5"] = d8
    wb.save(path)


class ChecklistTests(unittest.TestCase):
    def test_checks_come_from_the_words_of_the_request(self):
        d = r"C:\x"
        cases = {
            rf"Write only the code from that line to {d}\answer.txt.": ["answer.txt exists", "one value only"],
            rf"Create a 300x200 pixel PNG image at {d}\halves.png.": ["halves.png exists", "300x200 pixels"],
            "Using Notepad, write exactly this line: Room 431 - bring 12 copies\n" + rf"Save it as {d}\memo.txt and leave that file open in Notepad.": [
                "memo.txt exists", "contains 'Room 431 - bring 12 copies'", "window showing 'memo' is open"],
            rf"Write exactly this line: Meeting at 3. Save it as {d}\m.txt and leave it open.": ["m.txt contains 'Meeting at 3'"],
            "Open the Windows Calculator app, compute 451 x 31 in it, and leave the result showing.": ["the screen shows '13981'"],
            rf"Somewhere inside {d}\projects there is a folder named client_431. Open that folder in File Explorer and leave it open.": [
                "window showing 'client_431' is open"],
            rf"Add up the amounts in {d}\sales.csv and save the result to {d}\totals.json as a JSON object.": ["totals.json exists", "JSON object"],
        }
        for goal, wants in cases.items():
            labels = " | ".join(c.label() for c in Contract.from_goal(goal).checks)
            for w in wants:
                self.assertIn(w, labels, goal)
        self.assertEqual(Contract.from_goal("Fill the form and press Register once.").checks, [])

    def test_a_workbook_is_checked_cell_by_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "o.xlsx")
            rows = Check("xlsx_cell", path=p, cell="D2:D4", expect="B{r}*C{r}", mode="expr_plain")
            total = Check("xlsx_cell", path=p, cell="D5", expect="SUM(D2:D4)", mode="expr_plain")
            _workbook(p)
            self.assertEqual(rows.evaluate(), (True, "D2..D4 correct"))
            self.assertEqual(total.evaluate(), (False, "D5 is empty"))
            _workbook(p, d8=1134 + 585 + 1056)
            self.assertTrue(total.evaluate()[0])
            _workbook(p, d8=999)
            self.assertEqual(total.evaluate(), (False, "D5 = 999, expected 2775"))
            _workbook(p, d8="=SUM(D2:D4)", formulas=True)
            self.assertIn("holds a formula", rows.evaluate()[1], "the request said plain numbers")
            self.assertTrue(Check("xlsx_cell", path=p, cell="D5", expect="SUM(D2:D4)", mode="expr").evaluate()[0], "formulas are evaluated")

    def test_one_value_and_exact_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.txt"
            one = Check("file_text", path=str(p), mode="single_value")
            for text, ok in (("X58588", True), ("Lamp K37\n", True), ("Code: X58588", False), ("ERROR code=X1", False), ("a\nb", False)):
                p.write_text(text, encoding="utf-8")
                self.assertEqual(one.evaluate()[0], ok, text)
            self.assertEqual(one.evaluate()[0], False)
            p.unlink()
            self.assertEqual(one.evaluate(), (False, "missing"))

    def test_planner_checks_must_be_grounded_in_the_request(self):
        goal = r"In the workbook C:\x\o.xlsx, fill D2:D7 with Quantity times Price, and put the grand total in D8."
        c = Contract.from_goal(goal)
        added = c.add_planner_checks([
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "D8", "expect": "SUM(D2:D7)", "mode": "expr_plain"},
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "D2:D7", "expect": "B{r}*C{r}", "mode": "expr"},
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "E9", "expect": "SUM(D2:D7)", "mode": "expr"},  # E9 not in request
            {"kind": "xlsx_cell", "path": r"C:\y\other.xlsx", "cell": "D8", "expect": "1", "mode": "expr"},  # other file
            {"kind": "file_text", "path": r"C:\x\o.xlsx", "expect": "4451", "mode": "equals"},  # a guessed value
            {"kind": "window_open", "expect": "o.xlsx"},  # not a planner kind
            # What gemini-3.1-flash-lite really proposed on 2026-12-22: no expected value at all.
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "D8", "expect": "", "mode": "equals"},
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "D2:D7", "expect": "", "mode": "expr_plain"},
            {"kind": "xlsx_cell", "path": r"C:\x\o.xlsx", "cell": "D8", "expect": "the grand total", "mode": "expr"},
        ])
        self.assertEqual([a.cell for a in added], ["D8", "D2:D7"])
        self.assertTrue(all(a.source == "planner" and a.droppable for a in added), "a model's reading can be set aside")
        ex = Contract.from_goal(r'Save totals to C:\x\t.json as a JSON object, for example {"North": 1}.')
        self.assertEqual(ex.add_planner_checks([{"kind": "json_file", "path": r"C:\x\t.json", "expect": "North"}]), [], "examples are not rules")

    def test_only_fuzzy_checks_can_be_set_aside(self):
        c = Contract(goal="g", checks=[Check("window_open", expect="memo"), Check("file_exists", path=r"C:\nowhere\x.txt")])
        st = c.evaluate(MagicMock(open_windows=[MagicMock(title="Other", is_minimized=False)]))
        self.assertEqual(len(st.failing), 2)
        self.assertEqual(c.blocker(st)[0].kind, "window_open")
        c.checks.reverse()
        for _ in range(5):
            self.assertEqual(c.blocker(c.evaluate(None))[0].kind, "file_exists", "a missing file always blocks")
        fuzzy = Contract(goal="g", checks=[Check("window_open", expect="memo")])
        snap = MagicMock(open_windows=[MagicMock(title="Other", is_minimized=False)])
        results = [fuzzy.blocker(fuzzy.evaluate(snap)) for _ in range(3)]
        self.assertIsNotNone(results[0])
        self.assertIsNotNone(results[1])
        self.assertIsNone(results[2], "set aside after blocking twice")
        self.assertTrue(fuzzy.checks[0].dropped)

    def test_helpers(self):
        self.assertEqual(safe_arith("451 x 31"), 13981)
        self.assertEqual(safe_arith("(2+3)*4/2"), 10)
        self.assertIsNone(safe_arith("__import__('os')"))
        self.assertEqual(expand_range("D2:D4"), ["D2", "D3", "D4"])
        self.assertEqual(len(expand_range("A1:B2")), 4)
        ins, outs = goal_files(r"Read the total in C:\x\b.txt and write only that number to C:\x\answer.txt.")
        self.assertEqual(([p.name for p in ins], [p.name for p in outs]), (["b.txt"], ["answer.txt"]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "o.xlsx"
            _workbook(p)
            first = file_signature(p)
            _workbook(p)  # saved again, same cells: a zip with new timestamps
            self.assertEqual(file_signature(p), first)
            _workbook(p, d8=5)
            self.assertNotEqual(file_signature(p), first)


def _loop_driver(escalate, goal_snapshot=None, max_steps=12, exec_note=lambda i: "File updated successfully."):
    from decision2_driver import Decision2Driver

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_safety_gate import _form_snapshot

    b = MagicMock()
    b.dry_run, b.execution_mode, b.browser_dom = False, "drive", None
    b.browser_tabs.return_value = None
    b.capture_snapshot.side_effect = lambda *a: ((goal_snapshot or _form_snapshot)(), 0.0)
    b.execute.return_value = b.wait_until_settled.return_value = (True, "ok")
    drv = Decision2Driver(bridge=b, api_key="x", max_steps=max_steps, trajectory_log_dir="", enable_memory=False, enable_omniparser=False)
    el = _form_snapshot().elements[0]
    drv._decide_full_step_d2 = lambda *a: ("act_escalate_text", 0.9, 0.0, 0, 0, 0, 0, True, {"el_1": el}, {}, {}, {}, 1.0)
    drv._escalate_one_step = MagicMock(side_effect=escalate)
    drv._reflect_on_stall = MagicMock(return_value=None)
    drv.decision2 = MagicMock()
    drv.decision2.verify_mark_done.return_value = (True, 0.99, 0.0, 0.0)
    calls = {"n": 0}

    def exec_(act, snap):
        calls["n"] += 1
        return True, act.action, exec_note(calls["n"])

    drv._to_decision_and_exec = exec_
    return drv


class ProgressTests(unittest.TestCase):
    def test_a_loop_that_changes_nothing_stops_honestly(self):
        from decision2_driver import EscalatedAction

        drv = _loop_driver(lambda *a: EscalatedAction(action="run_python", text="print(1)"), max_steps=25)
        res = drv.run_goal("Tidy the workbook")
        self.assertEqual(res.end_reason, "stuck")
        self.assertLessEqual(res.steps, 9, "stops long before 25 steps")
        seen = str(drv._escalate_one_step.call_args_list)
        self.assertIn("NO_PROGRESS", seen)
        drv._reflect_on_stall.assert_called()

    def test_real_progress_is_not_mistaken_for_a_loop(self):
        from decision2_driver import EscalatedAction

        drv = _loop_driver(lambda *a: EscalatedAction(action="run_python", text="print(1)"), max_steps=10,
                           exec_note=lambda i: f"processed row {i}")
        res = drv.run_goal("Process every row")
        self.assertEqual(res.end_reason, "max_steps", "ran to the step limit: each step printed something new")
        self.assertNotIn("NO_PROGRESS", str(drv._escalate_one_step.call_args_list))

    def test_done_is_refused_from_the_checklist_without_asking_a_model(self):
        from decision2_driver import EscalatedAction

        with tempfile.TemporaryDirectory() as tmp:
            answer = Path(tmp) / "answer.txt"
            drv = _loop_driver(lambda *a: EscalatedAction(action="done", reason="finished"), max_steps=3)
            res = drv.run_goal(f"Write only the code to {answer}.")
            self.assertFalse(res.done)
            self.assertIn("checklist: answer.txt exists and is not empty -> now: missing", " ".join(h.note for h in res.history))
            drv.decision2.verify_mark_done.assert_not_called()

    def test_finished_work_is_accepted_and_the_checklist_reaches_the_planner(self):
        from decision2_driver import EscalatedAction

        with tempfile.TemporaryDirectory() as tmp:
            answer = Path(tmp) / "answer.txt"
            steps = iter([EscalatedAction(action="write_file", file_path=str(answer), text="X1"), EscalatedAction(action="done")])

            def exec_note(i):
                answer.write_text("X1", encoding="utf-8")
                return "Wrote 2 chars."

            drv = _loop_driver(lambda *a: next(steps), max_steps=4, exec_note=exec_note)
            drv._output_problem = MagicMock(return_value="")
            res = drv.run_goal(f"Write only the code to {answer}.")
            self.assertTrue(res.done, res.reason)
            self.assertIn("CHECKLIST now 2/2: all pass", str(drv._escalate_one_step.call_args_list[-1]))


class PlannerPromptTests(unittest.TestCase):
    def driver(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_safety_gate import PlannerSpeedAndEvidenceTests

        return PlannerSpeedAndEvidenceTests.driver(self, {"m": (0.0, '{"action": "wait"}')})

    def test_fixed_rules_come_first_and_never_change(self):
        from test_safety_gate import _form_snapshot

        drv = self.driver()
        sent = []
        drv._generate_first = lambda contents, *a, **k: sent.append(contents) or None
        drv._call_openrouter_schema = lambda *a: None
        for goal in ("first goal", "another goal entirely"):
            drv._escalate_one_step(goal, _form_snapshot(), ["Step 1: x"], "hint")
        self.assertIsInstance(sent[0][0], str)
        self.assertEqual(sent[0][0], sent[1][0], "byte-identical prefix, so it can be cached")
        self.assertIn("GENERAL TOOLS & RULES", sent[0][0])
        self.assertNotIn("first goal", sent[0][0])
        self.assertIn("GOAL: first goal", sent[0][-1])

    def test_extra_checks_are_asked_once_in_the_background_and_must_be_grounded(self):
        import time as _t

        from decision2_driver import CheckProposal, CheckSpec, EscalatedAction

        drv = self.driver()
        self.assertNotIn("checks", EscalatedAction.model_fields, "kept out of the action: it broke flash-lite's write_file")
        goal = r"In the workbook C:\x\o.xlsx, put the grand total of D2:D7 in D8."
        drv._goal_outputs = [Path(r"C:\x\o.xlsx")]
        drv._contract = Contract.from_goal(goal)
        asked = []
        good = CheckSpec(kind="xlsx_cell", path=r"C:\x\o.xlsx", cell="D8", expect="SUM(D2:D7)", mode="expr")
        guessed = good.model_copy(update={"cell": "E9"})
        drv._generate_first = lambda contents, *a, **k: asked.append(contents[0]) or CheckProposal(checks=[good, guessed])
        drv._start_check_proposal(goal)
        for _ in range(50):
            if drv._proposed_checks is not None:
                break
            _t.sleep(0.02)
        self.assertTrue(drv._merge_proposed_checks())
        self.assertEqual([c.cell for c in drv._contract.checks], ["D8"])
        self.assertIn("REQUEST: " + goal, asked[0])
        self.assertFalse(drv._merge_proposed_checks(), "merged once")
        drv._goal_outputs = [Path(r"C:\x\answer.txt")]
        asked.clear()
        drv._start_check_proposal("write only the code to C:\\x\\answer.txt")
        _t.sleep(0.1)
        self.assertEqual(asked, [], "a plain text answer needs no extra call")


class BatchExpectationTests(unittest.TestCase):
    def snap(self, title="Shop", texts=(), value="1"):
        from schemas import BoundingBox, ScreenSnapshot, UIElement

        els = [UIElement(id=1, name="Quantity", control_type="Spinner", value=value, bbox=BoundingBox(left=200, top=160, right=380, bottom=188))]
        els += [UIElement(id=10 + i, name=t, control_type="Text", bbox=BoundingBox(left=10, top=10, right=90, bottom=30)) for i, t in enumerate(texts)]
        return ScreenSnapshot(timestamp=1.0, window_title=title, width=1920, height=1080, dom_hash="h", elements=els)

    def test_expected_results_are_read_from_the_screen(self):
        from decision2_driver import expectation_met

        s = self.snap("Save As", texts=["Added to your basket"], value="2")
        self.assertTrue(expectation_met("window:save as", s)[0])
        self.assertTrue(expectation_met("shows:Added to your basket", s)[0])
        self.assertTrue(expectation_met("Added to your", s)[0], "no prefix means 'shows'")
        self.assertFalse(expectation_met("gone:Added to your basket", s)[0])
        self.assertEqual(expectation_met("value:Quantity=3", s), (False, "'Quantity' is '2'"))
        self.assertTrue(expectation_met("value:quantity=2", s)[0])
        self.assertFalse(expectation_met(r"file:C:\nowhere\x.txt", s)[0])

    def driver(self, screens):
        from decision2_driver import Decision2Driver

        b = MagicMock()
        b.dry_run, b.execution_mode, b.browser_dom = False, "drive", None
        b.capture_snapshot.side_effect = [(s, 0.0) for s in screens] + [(screens[-1], 0.0)] * 40
        drv = Decision2Driver(bridge=b, api_key="x", trajectory_log_dir="", enable_memory=False, enable_omniparser=False)
        drv._stop_check = None
        return drv

    def test_a_batch_stops_at_the_first_surprise(self):
        from decision2_driver import EscalatedAction, MicroStep

        drv = self.driver([self.snap(texts=["Your basket is empty"])])
        done = []
        real = drv._to_decision_and_exec
        drv._to_decision_and_exec = lambda a, s: (done.append(a.action) or (True, a.action, "ok")) if a.action != "batch_steps" else real(a, s)
        act = EscalatedAction(action="batch_steps", batch_steps=[
            MicroStep(action="click", element_id=1, expect="shows:Added to your basket"),
            MicroStep(action="type", text="2"),
        ])
        ok, desc, note = drv._to_decision_and_exec(act, self.snap())
        self.assertEqual(done, ["click"], "the second step never ran")
        self.assertIn("EXPECTED 'shows:Added to your basket' after step 1", note)
        self.assertEqual(desc, "batch_steps(1/2)")

    def test_an_expected_new_window_does_not_stop_the_batch(self):
        from decision2_driver import EscalatedAction, MicroStep

        drv = self.driver([self.snap("Save As")])
        done = []
        real = drv._to_decision_and_exec
        drv._to_decision_and_exec = lambda a, s: (done.append(a.action) or (True, a.action, "ok")) if a.action != "batch_steps" else real(a, s)
        act = EscalatedAction(action="batch_steps", batch_steps=[
            MicroStep(action="hotkey", keys=["ctrl", "s"], expect="window:Save As"),
            MicroStep(action="type", text="memo.txt", press_enter=True),
        ])
        ok, desc, note = drv._to_decision_and_exec(act, self.snap("memo - Notepad"))
        self.assertEqual(done, ["hotkey", "type"])
        self.assertIn("as expected: window:Save As", note)


class RouteMemoryTests(unittest.TestCase):
    def test_routes_are_counted_by_real_progress_and_store_no_content(self):
        from route_memory import RouteMemory

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "routes.json"
            m = RouteMemory(str(p))
            keys = RouteMemory.keys("orders_secret_2031.xlsx - Excel", [".xlsx"])
            self.assertEqual(keys, ["app:excel", "files:.xlsx"])
            self.assertEqual(m.hint(keys), "", "nothing to say yet")
            for i in range(4):
                m.record(keys, "run_python", True)
                m.record(keys, "click", i == 0)
                m.record(keys, "done", True)  # not a route
            hint = RouteMemory(str(p)).hint(keys)
            self.assertIn("script 4/4", hint)
            self.assertIn("screen 1/4", hint)
            self.assertLess(hint.index("script"), hint.index("screen"), "best route first")
            self.assertNotIn("secret", p.read_text(encoding="utf-8"))

    def test_off_when_memory_is_off(self):
        from decision2_driver import Decision2Driver

        drv = Decision2Driver(bridge=MagicMock(), api_key="x", trajectory_log_dir="", enable_memory=False, enable_omniparser=False)
        self.assertIsNone(drv.route_memory.path)
        self.assertIsNone(drv.skill_book.path)


class SkillTests(unittest.TestCase):
    GOAL = r"Read the last word of {d}\in.txt and write only that word to {d}\answer.txt."

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def folder(self, name, word):
        d = self.root / name
        d.mkdir()
        (d / "in.txt").write_text(f"alpha beta {word}", encoding="utf-8")
        return d

    def script(self, d):
        return f"w=open(r'{d}\\in.txt').read().split()[-1]\nopen(r'{d}\\answer.txt','w').write(w)"

    def run_driver(self, d, planner, skills):
        from decision2_driver import EscalatedAction

        def exec_note(i):
            return "ran"

        drv = _loop_driver(lambda *a: next(planner), max_steps=5, exec_note=exec_note)
        drv.skill_book.__init__(str(skills))
        drv._output_problem = MagicMock(return_value="")

        def exec_(act, snap):
            if act.action == "run_python":
                exec(act.text, {})
            return True, act.action, "ran"

        drv._to_decision_and_exec = exec_
        return drv, drv.run_goal(self.GOAL.format(d=d))

    def test_a_verified_method_is_saved_and_solves_the_next_goal_of_that_shape(self):
        from decision2_driver import EscalatedAction

        skills = self.root / "skills.json"
        d1 = self.folder("one", "K123")
        drv, res = self.run_driver(d1, iter([EscalatedAction(action="run_python", text=self.script(d1)), EscalatedAction(action="done")]), skills)
        self.assertTrue(res.done, res.reason)
        self.assertEqual(res.skill, "learned")
        self.assertNotIn(str(d1), skills.read_text(encoding="utf-8"), "paths become placeholders")

        d2 = self.folder("two", "Z987")
        drv, res = self.run_driver(d2, iter([]), skills)
        self.assertTrue(res.done, res.reason)
        self.assertEqual(res.skill, "replayed")
        self.assertEqual((d2 / "answer.txt").read_text(encoding="utf-8"), "Z987")
        drv._escalate_one_step.assert_not_called()
        self.assertEqual(res.steps, 1)

    def test_an_answer_copied_from_the_screen_is_not_a_method(self):
        from decision2_driver import EscalatedAction

        skills = self.root / "skills.json"
        d1 = self.folder("one", "K123")
        copy = f"open(r'{d1}\\answer.txt','w').write('K123')"
        drv, res = self.run_driver(d1, iter([EscalatedAction(action="run_python", text=copy), EscalatedAction(action="done")]), skills)
        self.assertTrue(res.done, res.reason)
        self.assertEqual(res.skill, "")
        self.assertFalse(skills.exists())

    def test_a_method_that_keeps_failing_is_retired(self):
        from run_skills import SkillBook

        book = SkillBook(str(self.root / "s.json"))
        d1 = self.folder("one", "K123")
        goal = self.GOAL.format(d=d1)
        act = MagicMock(action="run_python", file_path="", text=self.script(d1), office_op="")
        self.assertEqual(book.learn(goal, [(act, True)], [d1 / "answer.txt"]), "")
        sk, steps = book.match(self.GOAL.format(d=self.root / "other"))
        self.assertIn(str(self.root / "other"), steps[0]["text"])
        for _ in range(3):
            book.outcome(sk, False)
        self.assertIsNone(book.match(goal))
        screen = MagicMock(action="click", file_path="", text="", office_op="")
        self.assertEqual(book.learn(goal, [(screen, True)], [d1 / "answer.txt"]), "used the screen")


class PauseTests(unittest.TestCase):
    def test_the_pause_lasts_until_after_the_last_input(self):
        import time as _t

        from safety_gate import RunControl

        ctl = RunControl(resume_after_sec=0.3)
        ctl._guard = MagicMock(last_human_input=0.0)
        ctl._on_takeover()
        for _ in range(4):  # the person keeps typing for ~0.6 s
            _t.sleep(0.15)
            ctl._guard.last_human_input = _t.monotonic()
            self.assertTrue(ctl.should_pause())
        _t.sleep(0.35)
        self.assertFalse(ctl.should_pause())
        ctl._guard.clear_takeover.assert_called_once()

    def test_only_the_persons_own_input_counts(self):
        from human_guard import HumanInputGuard

        g = HumanInputGuard()
        g._note_human()
        self.assertGreater(g.last_human_input, 0)
        g.last_human_input = 0.0
        with g.agent_acting():
            g._note_human()
        self.assertEqual(g.last_human_input, 0.0)

    def test_after_a_pause_the_task_window_comes_back_and_the_planner_is_told(self):
        from decision2_driver import EscalatedAction

        drv = _loop_driver(lambda *a: EscalatedAction(action="wait"), max_steps=3)
        drv.bridge.refocus.return_value = "brought the task window 'Product Desk' back to the front"
        pauses = iter([False, True, True, False] + [False] * 20)
        drv.run_goal("Tidy the page", pause_check=lambda: next(pauses))
        drv.bridge.refocus.assert_called_once_with("Product Desk")
        self.assertIn("PAUSED_FOR_USER", str(drv._escalate_one_step.call_args_list[-1]))


class GuardDuringGamesTests(unittest.TestCase):
    """A game's motor keeps cursor-move detection quiet; keys, clicks and Esc twice must still reach the guard."""

    def guard(self):
        from human_guard import HumanInputGuard

        self.events = []
        g = HumanInputGuard(on_human_takeover=lambda: self.events.append("takeover"), on_double_esc=lambda: self.events.append("stop"))
        g._watching = True
        return g

    def test_esc_twice_stops_even_while_moves_are_suppressed(self):
        g = self.guard()
        g.suppress_for(5.0)
        g._on_esc_press()
        g._on_esc_press()
        self.assertEqual(self.events, ["stop"])

    def test_a_key_is_a_takeover_but_a_suppressed_move_is_not(self):
        from human_guard import WM_KEYDOWN, WM_MOUSEMOVE, _KBDLLHOOKSTRUCT, _MSLLHOOKSTRUCT

        g = self.guard()
        g.suppress_for(5.0)
        move = _MSLLHOOKSTRUCT()
        move.pt.x, move.pt.y = 100, 100
        g._handle_mouse(WM_MOUSEMOVE, move)
        move.pt.x = 400
        g._handle_mouse(WM_MOUSEMOVE, move)
        self.assertEqual(self.events, [])
        self.assertFalse(g.takeover_active)
        key = _KBDLLHOOKSTRUCT()
        key.vkCode = 0x41
        g._handle_keyboard(WM_KEYDOWN, key)
        self.assertEqual(self.events, ["takeover"])
        self.assertTrue(g.takeover_active, "the flag the game loop reads")

    def test_software_cursor_moves_are_not_a_person(self):
        from human_guard import WM_MOUSEMOVE, _MSLLHOOKSTRUCT

        g = self.guard()
        move = _MSLLHOOKSTRUCT()
        move.flags = 0x01  # injected, e.g. a game re-centring the cursor
        for x in (100, 600, 100):
            move.pt.x = x
            g._handle_mouse(WM_MOUSEMOVE, move)
        self.assertEqual(self.events, [])
        move.flags = 0
        move.pt.x = 700
        g._handle_mouse(WM_MOUSEMOVE, move)
        self.assertEqual(self.events, ["takeover"])


class NoCodeTests(unittest.TestCase):
    def test_code_and_pasting_are_refused_when_the_goal_wants_the_apps_own_tools(self):
        from decision2_driver import EscalatedAction, _no_code_goal

        self.assertTrue(_no_code_goal("Draw a basketball using Paint's own tools. Do not create the picture with code"))
        self.assertTrue(_no_code_goal("draw it in paint without cheating"))
        self.assertFalse(_no_code_goal("Make a picture with a red rectangle and save it"))
        drv = _loop_driver(lambda *a: None)
        from decision2_driver import Decision2Driver

        drv._to_decision_and_exec = Decision2Driver._to_decision_and_exec.__get__(drv)
        drv._goal = "Open Paint and draw a basketball using Paint's own tools. Do not create the picture with code."
        drv._missing_sources, drv._goal_outputs, drv._futile = [], [], set()
        for action in ("run_python", "write_file", "paste_image"):
            ok, _, note = drv._to_decision_and_exec(EscalatedAction(action=action, text="x", file_path=r"C:\x\a.png"), MagicMock())
            self.assertFalse(ok)
            self.assertIn("REFUSED: the GOAL says to do this in the app itself", note)


class AppGuideTests(unittest.TestCase):
    def test_paint_canvas_is_found_and_the_guide_names_real_controls(self):
        import io

        from PIL import Image, ImageDraw

        from app_guides import app_guide, canvas_box

        im = Image.new("RGB", (1920, 1080), (32, 32, 32))  # dark workspace, ribbon above
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 1919, 165), fill=(44, 44, 44))
        d.rectangle((556, 173, 1365, 981), fill="white")
        d.rectangle((600, 250, 900, 550), fill=(34, 177, 76))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        self.assertEqual(canvas_box(buf.getvalue()), (290, 160, 711, 908))
        note = app_guide("Sans titre - Paint", buf.getvalue())
        self.assertIn("x_norm 290..711", note)
        for name in ("'Remplissage'", "'Couleur 1'", "'Nom du fichier'", "press enter"):
            self.assertIn(name, note)
        self.assertEqual(app_guide("Document - Notepad", buf.getvalue()), "")

    def test_expectations_read_french_names_and_skip_controls_that_do_not_exist(self):
        from decision2_driver import expectation_met

        snap = MagicMock()
        snap.elements = [MagicMock(name="a", value="", is_selected=True), MagicMock(value="Ali", is_selected=None)]
        snap.elements[0].name = "Couleur\u00a01 : Vert"
        snap.elements[1].name = "Prénom"
        snap.page_text, snap.window_title, snap.modal_dialog_title = [], "Sans titre - Paint", ""
        self.assertTrue(expectation_met("value:Couleur 1 : Vert=Vert", snap)[0])
        self.assertTrue(expectation_met("value:Couleur 1=selected", snap)[0])
        self.assertTrue(expectation_met("value:Prénom=ali", snap)[0])
        self.assertFalse(expectation_met("value:Prénom=Sara", snap)[0])
        met, note = expectation_met("value:Ovale=selected", snap)
        self.assertTrue(met)
        self.assertIn("not checked", note)
        self.assertTrue(expectation_met("shows:Couleur 1 : Vert", snap)[0])


class CanvasDrawTests(unittest.TestCase):
    def test_plans_are_checked_before_any_mouse_moves(self):
        from paint_draw import parse_plan

        items, problem = parse_plan('[{"shape": "circle", "from": [10, 10], "to": [30, 30], "color": "red", "fill": "red"}, '
                                    '{"shape": "fill", "at": [50, 50], "color": "Vert"}]')
        self.assertEqual(problem, "")
        self.assertEqual([i["shape"] for i in items], ["circle", "fill"])
        self.assertIn("unknown shape", parse_plan('[{"shape": "spiral", "from": [0, 0], "to": [1, 1]}]')[1])
        self.assertIn("unknown colour", parse_plan('[{"shape": "line", "from": [0, 0], "to": [1, 1], "color": "#123456"}]')[1])
        self.assertIn("'to' must be", parse_plan('[{"shape": "line", "from": [0, 0]}]')[1])
        self.assertIn("not valid JSON", parse_plan("[{shape: line}]")[1])

    def test_the_drawer_picks_colours_tool_and_fill_then_drags_inside_the_canvas(self):
        from paint_draw import PaintDrawer, parse_plan

        def el(name, ctype, x):
            e = MagicMock(control_type=ctype)
            e.name = name
            e.bbox = MagicMock(left=x, right=x + 10, top=80, bottom=90)
            return e

        names = [("Couleur\u00a01 : Noir", "RadioButton"), ("Couleur\u00a02 : Blanc", "RadioButton"), ("Rouge", "ListItem"),
                 ("Vert", "ListItem"), ("Ovale", "ListItem"), ("Crayon", "Button"), ("Remplissage de la forme", "Button"),
                 ("Remplissage uni", "MenuItem"), ("Aucun remplissage", "MenuItem"), ("Remplissage", "Button")]
        snap = MagicMock(width=1920, height=1080, mon_left=0, mon_top=0, elements=[el(n, t, i * 20) for i, (n, t) in enumerate(names)])
        bridge = MagicMock()
        bridge.capture_snapshot.return_value = (snap, 0.0)
        sender = MagicMock()
        drawer = PaintDrawer(bridge, sender, pause=0)
        drawer._canvas = lambda: (556, 173, 1365, 981)
        items, _ = parse_plan('[{"shape": "circle", "from": [0, 0], "to": [100, 100], "color": "red", "fill": "red"}]')
        ok, note = drawer.draw(items)
        self.assertTrue(ok, note)
        clicked = [c.args for c in sender.click_mouse.call_args_list]
        order = [names[int(x // 20)][0] for x, _ in clicked]
        self.assertEqual(order, ["Crayon", "Couleur\u00a02 : Blanc", "Rouge", "Couleur\u00a01 : Noir", "Rouge", "Ovale",
                                 "Remplissage de la forme", "Remplissage uni", "Crayon"])
        (x1, y1, x2, y2), _ = sender.drag_mouse.call_args
        for got, want in zip((x1, y1, x2, y2), (558, 175, 1363, 979)):  # a circle box is made square: 1px off
            self.assertLessEqual(abs(got - want), 1)

    def test_paint_guide_offers_canvas_draw_and_drags_go_to_the_planner(self):
        from app_guides import app_guide, app_guide_applies

        self.assertIn("canvas_draw", app_guide("drawing.png - Paint", b""))
        self.assertTrue(app_guide_applies("Sans titre - Paint"))
        self.assertFalse(app_guide_applies("Paint the town - Google Chrome"))


if __name__ == "__main__":
    unittest.main()


class BrokenPlanTests(unittest.TestCase):
    def test_usual_json_slips_are_mended(self):
        from paint_draw import parse_plan
        missing_comma = '[{"shape": "rectangle", "from": [0, 0], "to": [50, 100], "fill": "green"} {"shape": "circle", "from": [40, 30], "to": [60, 70], "fill": "red"}]'
        items, problem = parse_plan(missing_comma)
        self.assertEqual(problem, "")
        self.assertEqual(len(items), 2)
        trailing = "[{'shape': 'square', 'from': [10, 10], 'to': [20, 20], 'fill': 'blue',},]"
        items, problem = parse_plan(trailing)
        self.assertEqual((len(items), problem), (1, ""))
        fenced = '```json\n[{"shape": "line", "from": [0, 0], "to": [100, 100], "color": "black"}]\n```'
        self.assertEqual(parse_plan(fenced)[1], "")

    def test_one_broken_item_does_not_lose_the_rest(self):
        from paint_draw import parse_plan
        text = '[{"shape": "rectangle", "from": [0, 0], "to": [50, 100], "fill": "green"}, {"shape": "circle", "from": [40 30], "to": [60, 70]}, {"shape": "fill", "at": [75, 50], "color": "white"}]'
        items, problem = parse_plan(text)
        self.assertEqual(problem, "")
        self.assertEqual([i["shape"] for i in items], ["rectangle", "fill"])


class NoPictureRetryTests(unittest.TestCase):
    def test_backup_retries_without_the_picture_when_image_screening_is_down(self):
        import json
        import io
        import urllib.error
        from unittest import mock
        from pydantic import BaseModel
        import decision2_driver as dd

        class Ans(BaseModel):
            action: str

        sent = []

        def fake_urlopen(req, timeout=0):
            body = json.loads(req.data.decode("utf-8"))
            parts = body["messages"][0]["content"]
            sent.append(len(parts))
            if len(parts) == 2:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {},
                                             io.BytesIO(b'{"error":{"message":"content safety screening is temporarily unavailable"}}'))
            resp = mock.MagicMock()
            resp.__enter__.return_value.read.return_value = json.dumps({"choices": [{"message": {"content": '{"action": "click"}'}}]}).encode()
            return resp

        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        with mock.patch.object(dd.urllib.request, "urlopen", side_effect=fake_urlopen):
            ans = drv._call_chat_schema("NVIDIA", "http://x", "k", "m", {}, b"jpeg", "PROMPT", Ans)
        self.assertEqual(ans.action, "click")
        self.assertEqual(sent, [2, 1], "first with the picture, then once without")


class RedrawGuardTests(unittest.TestCase):
    def test_third_full_redraw_is_refused_and_asks_for_a_save(self):
        from unittest import mock
        import decision2_driver as dd
        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        drv._goal = "draw a sun in Paint using Paint's own tools"
        act = dd.EscalatedAction(action="canvas_draw", text="[]")
        with mock.patch.object(dd.Decision2Driver, "_canvas_draw", return_value=(True, "canvas_draw(3 shapes)", "canvas_draw: drew 3/3 items")):
            r1 = drv._to_decision_and_exec(act, mock.MagicMock())
            r2 = drv._to_decision_and_exec(act, mock.MagicMock())
            r3 = drv._to_decision_and_exec(act, mock.MagicMock())
        self.assertTrue(r1[0] and r2[0])
        self.assertFalse(r3[0])
        self.assertIn("save it now", r3[2])


class PerMilleTests(unittest.TestCase):
    def test_per_mille_coordinates_are_rescaled(self):
        from paint_draw import parse_plan
        items, problem = parse_plan('[{"shape": "square", "from": [200, 400], "to": [500, 700], "fill": "yellow"}]')
        self.assertEqual(problem, "")
        self.assertEqual(items[0]["from"], [20.0, 40.0])
        self.assertEqual(items[0]["to"], [50.0, 70.0])
        items, _ = parse_plan('[{"shape": "square", "from": [20, 40], "to": [50, 100]}]')
        self.assertEqual(items[0]["to"], [50, 100], "percent stays percent")


class BlindRedrawTests(unittest.TestCase):
    def test_blind_planner_gets_one_drawing(self):
        from unittest import mock
        import decision2_driver as dd
        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        drv._goal = "draw a sun in Paint using Paint's own tools"
        drv._last_answer_blind = True
        act = dd.EscalatedAction(action="canvas_draw", text="[]")
        with mock.patch.object(dd.Decision2Driver, "_canvas_draw", return_value=(True, "canvas_draw(3 shapes)", "canvas_draw: drew 3/3 items")):
            r1 = drv._to_decision_and_exec(act, mock.MagicMock())
            r2 = drv._to_decision_and_exec(act, mock.MagicMock())
        self.assertTrue(r1[0])
        self.assertFalse(r2[0])
        self.assertIn("cannot see the screen", r2[2])


class SaveAfterRefusalsTests(unittest.TestCase):
    def test_second_refused_redraw_saves_to_the_goal_path(self):
        from unittest import mock
        import decision2_driver as dd
        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        drv._goal = r"Open Microsoft Paint and draw a sun using Paint's own tools. Save it as C:\tmp\x\sun_1.png and leave it open."
        drv._last_answer_blind = True
        drv.bridge = mock.MagicMock()
        drv.bridge.execute.return_value = (True, "Typed 20 chars + Enter.")
        drv.bridge.capture_snapshot.return_value = (mock.MagicMock(), None)
        snap = mock.MagicMock()
        snap.window_title = "Sans titre - Paint"
        act = dd.EscalatedAction(action="canvas_draw", text="[]")
        with mock.patch.object(dd.Decision2Driver, "_canvas_draw", return_value=(True, "c", "canvas_draw: drew 3/3 items")), \
                mock.patch.object(dd.time, "sleep"):
            drv._to_decision_and_exec(act, snap)
            r2 = drv._to_decision_and_exec(act, snap)
            r3 = drv._to_decision_and_exec(act, snap)
        self.assertFalse(r2[0])
        self.assertTrue(r3[0])
        self.assertEqual(r3[1], "save_as")
        typed = [c.args[0] for c in drv.bridge.execute.call_args_list if c.args[0].text]
        self.assertEqual(typed[0].text, r"C:\tmp\x\sun_1.png")
        self.assertTrue(typed[0].press_enter)


class NewPictureGuardTests(unittest.TestCase):
    def test_ctrl_n_after_drawing_in_paint_is_refused(self):
        from unittest import mock
        import decision2_driver as dd
        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        drv._goal = "draw a house in Paint using Paint's own tools"
        drv._drew_ok = True
        drv.bridge = mock.MagicMock()
        snap = mock.MagicMock()
        snap.window_title = "Sans titre - Paint"
        ok, _, note = drv._to_decision_and_exec(dd.EscalatedAction(action="hotkey", keys=["ctrl", "n"]), snap)
        self.assertFalse(ok)
        self.assertIn("draw over it", note)
        drv.bridge.execute.assert_not_called()
        drv._drew_ok = False
        self.assertFalse(drv._new_picture_would_lose_drawing(["ctrl", "n"], snap), "nothing drawn yet: allowed")


class SaveBoxSnapTests(unittest.TestCase):
    def test_made_up_file_name_control_snaps_to_the_real_box(self):
        from unittest import mock
        import decision2_driver as dd
        drv = dd.Decision2Driver.__new__(dd.Decision2Driver)
        drv._goal = "save it"
        drv._futile, drv._last_sig, drv._same_results = set(), "", []
        drv._missing_sources = []
        drv.bridge = mock.MagicMock()
        drv.bridge.execute.return_value = (True, "Typed")
        box = mock.MagicMock(id=7, control_type="Edit", is_enabled=True)
        box.name = "Nom du fichier :"
        box.short_label.return_value = "[7] Nom du fichier"
        snap = mock.MagicMock()
        snap.elements = [box]
        snap.get_element.return_value = None
        snap.window_title = "Enregistrer sous"
        snap.modal_dialog_title = "Enregistrer sous"
        act = dd.EscalatedAction(action="type", element_id=1001, target_name="File name", text=r"C:\tmp\a.png", press_enter=True)
        ok, _, _ = drv._to_decision_and_exec(act, snap)
        self.assertTrue(ok)
        dec = drv.bridge.execute.call_args.args[0]
        self.assertEqual(dec.target_element_id, 7)


class RoundCircleTests(unittest.TestCase):
    def test_circle_boxes_are_made_square(self):
        from paint_draw import _square
        a, b = _square((100, 100), (300, 200))
        self.assertEqual(b[0] - a[0], b[1] - a[1])
        self.assertEqual(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (200, 150), "same centre")


class CrescentTests(unittest.TestCase):
    def test_crescent_outline_is_open_on_the_asked_side(self):
        from PIL import Image, ImageDraw
        from paint_draw import crescent_points, parse_plan
        for side, (open_px, back_px) in {"right": ((150, 100), (30, 100)), "left": ((50, 100), (170, 100)),
                                         "up": ((100, 50), (100, 170))}.items():
            im = Image.new("L", (200, 200), 0)
            ImageDraw.Draw(im).polygon(crescent_points((20, 20), (180, 180), side), fill=255)
            self.assertEqual(im.getpixel((100, 100)), 0, f"{side}: the middle is open")
            self.assertEqual(im.getpixel(open_px), 0, f"{side}: open toward {side}")
            self.assertEqual(im.getpixel(back_px), 255, f"{side}: solid at the back")
        items, problem = parse_plan('[{"shape": "moon", "from": [30, 30], "to": [60, 60], "fill": "red"}]')
        self.assertEqual((items[0]["shape"], problem), ("crescent", ""))

    def test_the_drawer_clicks_the_crescent_out_with_the_polygon_tool(self):
        from unittest import mock
        from paint_draw import PaintDrawer, crescent_points
        dr = PaintDrawer.__new__(PaintDrawer)
        dr.sender, dr.pause, dr.box = mock.MagicMock(), 0, (100, 100, 900, 900)
        dr._click_el = mock.MagicMock(return_value=True)
        dr._menu_pick = mock.MagicMock(return_value=True)
        with mock.patch("paint_draw.time.sleep"):
            ok, _ = dr._crescent({"from": [25, 25], "to": [75, 75], "open": "right"}, "Rouge", "Rouge")
        self.assertTrue(ok)
        dr._click_el.assert_any_call("Polygone", "ListItem")
        n = len(crescent_points((0, 0), (1, 1)))
        self.assertEqual(dr.sender.drag_mouse.call_count, 1)
        clicks = [c.args[:2] for c in dr.sender.click_mouse.call_args_list]
        self.assertEqual(len(clicks), n - 1, "every corner after the first side, then back to the start")
        first = dr.sender.drag_mouse.call_args.args[:2]
        self.assertEqual(tuple(clicks[-1]), tuple(first), "closed at the start")


class KeepSquareTests(unittest.TestCase):
    def test_stars_and_regular_polygons_keep_their_proportions(self):
        from paint_draw import KEEP_SQUARE
        for kind in ("circle", "star5", "star", "pentagon", "hexagon"):
            self.assertIn(kind, KEEP_SQUARE)
        for kind in ("ellipse", "rectangle", "triangle", "heart", "line"):
            self.assertNotIn(kind, KEEP_SQUARE, "a stretched box is the point of these")
