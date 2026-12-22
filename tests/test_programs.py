"""Plans of several steps: finding controls, carrying plans out, surprises, the loop and its safety. Offline."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fake_app as fa  # noqa: E402
import program_runner as pr  # noqa: E402
from plan_program import PROGRAM_RULES, PlanProgram, ProgramStep as S, find_target, fold, usable  # noqa: E402
from program_skills import _step_dict  # noqa: E402
from success_judge import CONFIRMED, REFUTED, UNSURE, Verdict  # noqa: E402

pr.APPEAR = 0.4  # the real patience would only slow the tests down
pr.PATIENCE = {k: 0.4 for k in pr.PATIENCE}


def snap_of(*specs, **kw):
    app = fa.FakeApp({"s": {"title": kw.get("title", "T"), "controls": list(specs)}}, {}, "s")
    return app.quick_look()


class TargetTests(unittest.TestCase):
    def test_names_match_the_way_a_person_reads_them(self):
        self.assertEqual(fold("&Enregistrer sous…\tCtrl+Maj+S"), "enregistrer sous")
        s = snap_of("MenuItem:Enregistrer sous...", "Button:Enregistrer", "Edit:Nom du fichier\u00a0:", "Text:Nom du fichier")
        self.assertEqual(find_target(S(do="click", target="Save as | Enregistrer sous"), s).element.id, 1)
        self.assertEqual(find_target(S(do="click", target="enregistrer"), s).element.id, 2)
        self.assertEqual(find_target(S(do="type", target="Nom du fichier", text="x"), s).element.id, 3, "the field, not its label")

    def test_two_with_the_same_name_are_told_apart_or_left_open(self):
        s = snap_of("Button:Open", "TabItem:Open", "Button:Delete", "Button:Delete")
        self.assertEqual(find_target(S(do="click", target="Open", role="TabItem"), s).element.id, 2)
        f = find_target(S(do="click", target="Delete", role="Button"), s)
        self.assertIsNone(f.element)
        self.assertEqual([e.id for e in f.options], [3, 4])
        self.assertEqual(find_target(S(do="click", target="Delete", element_id=4), s, same_screen=True).element.id, 4)
        self.assertIsNone(find_target(S(do="click", target="Delete", element_id=4), s, same_screen=False).element, "an old id proves nothing")

    def test_a_vaguely_similar_name_is_never_simply_taken(self):
        s = snap_of("Button:Save copy to the cloud", "Button:Bold")
        f = find_target(S(do="click", target="Save"), s)
        self.assertIsNone(f.element)
        self.assertEqual(len(f.options), 1)
        self.assertEqual(find_target(S(do="click", target="Print"), s).options, [])

    def test_unusable_steps_cut_the_plan_and_its_promise(self):
        p, why = usable(PlanProgram(answer="steps", done_after=True, steps=[S(do="click", target="A"), S(do="write_file", path="C:\\x"), S(do="click", target="B")]))
        self.assertEqual((len(p.steps), p.done_after), (1, False))
        self.assertIn("without content", why)
        self.assertIsNone(usable(PlanProgram(answer="steps", steps=[S(do="fly")]))[0])
        self.assertEqual(usable(PlanProgram(answer="steps", steps=[S(do="press", keys=["a"])]))[0].steps[0].do, "hotkey")
        self.assertNotIn("{", PROGRAM_RULES, "fixed text: it can be cached")


class RunnerTests(unittest.TestCase):
    def runner(self, app, d2=None, **kw):
        drv = fa.make_driver(app, d2, **kw)
        drv._begin_run("write a note", None, None)
        drv.bridge.reset(None, goal="write a note")
        return pr.ProgramRunner(drv, "write a note", app_map=drv.app_map)

    SAVE = [S(do="type", target="Text area", text="hello"), S(do="click", target="File", role="MenuItem", expect="shows:Save as..."),
            S(do="click", target="Save as..."), S(do="type", target="File name", text="C:\\x\\note.txt", press_enter=True, expect="window:note.txt")]

    def test_a_whole_plan_runs_without_asking_any_model(self):
        for lag in (0, 2):
            app = fa.editor(lag=lag)
            r = self.runner(app)
            out = r.run(self.SAVE, app.quick_look())
            self.assertTrue(out.finished, out.surprise)
            self.assertEqual([x.ok for x in out.records], [True] * 4)
            self.assertTrue(out.records[-1].proven)
            self.assertEqual((out.d2_calls, app.now), (0, "saved"))

    def test_the_right_field_is_waited_for_instead_of_taking_another_one(self):
        app = fa.editor(lag=2)
        out = self.runner(app, fa.quick_model(pick="Text area")).run(self.SAVE, app.quick_look())
        self.assertTrue(out.finished, out.surprise)
        self.assertEqual([x for x in app.did if "note.txt" in x], ["type File name: C:\\x\\note.txt"])

    def test_saving_is_not_held_back_even_if_the_planner_calls_it_final(self):
        app = fa.editor()
        steps = self.SAVE[:3] + [S(do="type", target="File name", text="C:\\x\\note.txt"), S(do="click", target="Save", irreversible=True)]
        self.assertTrue(self.runner(app).run(steps, app.quick_look()).finished)
        app = fa.editor()
        out = self.runner(app).run([S(do="click", target="File"), S(do="click", target="Print", irreversible=True)], app.quick_look())
        self.assertIn("Print", out.held_back)

    def test_a_wrong_guess_of_the_planner_is_not_blamed_on_the_button(self):
        app = fa.editor()
        r = self.runner(app)
        for _ in range(3):
            app.now = "main"
            out = r.run([S(do="click", target="File", expect="window:Archive"), S(do="click", target="Nowhere")], app.quick_look())
            self.assertIn("'window:Archive' did not come true", out.surprise)
            self.assertTrue(out.records[0].ok)
        self.assertEqual(app.did.count("click File"), 3, "never refused")

    def test_a_box_ends_up_as_wanted_whatever_it_was_before(self):
        steps = [S(do="click", target="Reports", expect="value:Reports=ticked"), S(do="click", target="Adverts", expect="shows:Adverts [NOT TICKED]"),
                 S(do="click", target="Sounds")]
        for before in ({}, {"Reports": True}, {"Reports": True, "Adverts": True}):
            app = fa.FakeApp({"s": {"title": "T", "controls": ["Text:Reports", "CheckBox:Reports", "CheckBox:Adverts", "CheckBox:Sounds"]}}, {}, "s")
            app.boxes = {"Adverts": False, "Reports": False, **before}
            steps[1].expect = "value:Adverts=not ticked"
            steps[0].role = "CheckBox"
            out = self.runner(app).run(steps, app.quick_look())
            self.assertTrue(out.finished, out.surprise)
            self.assertEqual((app.boxes["Reports"], app.boxes["Adverts"], app.boxes["Sounds"]), (True, False, True))
            self.assertEqual(out.records[-1].state, "now ticked")
            self.assertEqual(out.d2_calls, 0, "read, not guessed")
        d = _step_dict(out.records[-1])
        self.assertEqual(d["expect"], "value:Sounds=ticked", "a learned method must not turn it over blindly")

    def test_state_words(self):
        s = snap_of("CheckBox:News*", "TabItem:Home*", "Edit:Mode=on")
        for expect, met in (("value:News=ticked", True), ("value:News=not ticked", False), ("value:News=décoché", False), ("shows:News [TICKED]", True),
                            ("shows:News [NOT TICKED]", False), ("value:Home=selected", True), ("value:Mode=on", True), ("value:Mode=off", False)):
            self.assertEqual(pr.check_expect(expect, s)[0], met, expect)

    def test_an_item_that_was_only_selected_is_opened(self):
        app = fa.FakeApp({"list": {"title": "Things", "controls": ["ListItem:Letters", "ListItem:Photos"]}, "in": {"title": "Letters", "controls": ["ListItem:a.txt"]}},
                         {("list", "open Letters"): "in"}, "list")
        out = self.runner(app).run([S(do="click", target="Letters", expect="window:Letters")], app.quick_look())
        self.assertTrue(out.finished, out.surprise)
        self.assertEqual((app.now, out.records[0].step.do), ("in", "double_click"))
        app.now = "list"
        out = self.runner(app).run([S(do="click", target="Photos")], app.quick_look())
        self.assertEqual((app.now, out.records[0].step.do), ("list", "click"), "selecting stays selecting")

    def test_the_users_old_pages_are_not_reopened(self):
        def page():
            return fa.FakeApp({"s": {"title": "Shop - Google Chrome", "modal": "Restaurer les pages ?", "controls": ["Button:Restaurer", "Button:Fermer", "Button:Buy list"]}}, {}, "s")

        app = page()
        out = self.runner(app).run([S(do="click", target="Restaurer")], app.quick_look())
        self.assertIn("NOT CLICKED", out.surprise)
        self.assertEqual(app.did, [])
        app = page()
        r = self.runner(app)
        r.drv.bridge.reset(None, goal="Restore the pages I had open")
        self.assertTrue(r.run([S(do="click", target="Restaurer")], app.quick_look()).finished)
        app = fa.FakeApp({"s": {"title": "Bin - Google Chrome", "controls": ["ListItem:plan.txt", "Button:Restore"]}}, {}, "s")
        self.assertTrue(self.runner(app).run([S(do="click", target="Restore")], app.quick_look()).finished, "another kind of restoring")

    def test_keys_wait_for_a_window_that_is_still_opening(self):
        app = fa.FakeApp({"list": {"title": "Things", "controls": ["ListItem:Letters"]}, "in": {"title": "Letters", "controls": ["Text:empty"]}},
                         {("list", "open Letters"): "in"}, "list")
        r = self.runner(app)
        with patch.object(r, "_quiet", wraps=r._quiet) as quiet:
            r.run([S(do="hotkey", keys=["ctrl", "x"]), S(do="double_click", target="Letters", expect="window:Letters"), S(do="hotkey", keys=["ctrl", "v"]),
                   S(do="hotkey", keys=["ctrl", "a"])], app.quick_look())
        self.assertEqual(quiet.call_count, 1, "only right after the window changed")

    def test_a_program_with_another_title_is_not_waited_for_to_the_end(self):
        app = fa.editor()
        app.screens["desk"] = {"title": "Desktop", "controls": ["ListItem:Bin"]}
        app.now = "desk"
        with patch.dict(pr.PATIENCE, {"launch_app": 30.0}):
            t0 = pr.time.monotonic()
            out = self.runner(app, fa.quick_model(worked=0.9)).run([S(do="launch_app", app="demo.exe", expect="window:Sans titre")], app.quick_look())
        self.assertTrue(out.finished, out.surprise)
        self.assertLess(pr.time.monotonic() - t0, 6)

    def test_files_say_whether_they_were_saved_in_this_run(self):
        from decision2_driver import _goal_path_facts

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp).resolve() / "a.txt"
            f.write_text("x", encoding="utf-8")
            now = f.stat().st_mtime
            self.assertIn("saved during this run", _goal_path_facts(f"Edit {f}", since=now - 5))
            self.assertIn("not changed during this run", _goal_path_facts(f"Edit {f}", since=now + 50))
            self.assertNotIn("during", _goal_path_facts(f"Edit {f}"))
            self.assertIn("at the start of this run it held: 'old'", _goal_path_facts(f"Edit {f}", since=now, before={str(f).lower(): "old"}))

    def test_words_that_rule_out_scripts(self):
        from decision2_driver import _no_code_goal

        for g in ("Move it in Explorer, not with a script", "Use Notepad itself, not a script.", "Do not use a script", "never run any code for this",
                  "without Python", "Fais-le sans script", "pas de code", "Draw it using Paint's own tools"):
            self.assertTrue(_no_code_goal(g), g)
        for g in ("Write a python script that sorts", "Enter the code K12, not K13", "Type the postcode", "If it is not there, code the page red", "note the code"):
            self.assertFalse(_no_code_goal(g), g)

    def test_a_path_that_ends_in_a_backslash_is_mended(self):
        from decision2_driver import _mend_paths

        bad = "import os; print(os.path.basename(os.path.dirname(r'C:\\Users\\me\\')))"
        with self.assertRaises(SyntaxError):
            compile(bad, "x", "exec")
        good = _mend_paths(bad)
        with patch("builtins.print") as said:
            exec(compile(good, "x", "exec"))
        said.assert_called_once_with("me")
        for same in ("print(1)", "def broken(", "x = r'C:\\a\\b'"):
            self.assertEqual(_mend_paths(same), same)

    def test_a_tab_that_is_open_already_is_fine(self):
        app = fa.FakeApp({"s": {"title": "T", "controls": ["TabItem:Orders*", "TabItem:Stock", "Edit:Code"]}}, {}, "s")
        out = self.runner(app).run([S(do="click", target="Orders", expect="shows:Code"), S(do="type", target="Code", text="K1")], app.quick_look())
        self.assertTrue(out.finished, out.surprise)
        out = self.runner(app).run([S(do="click", target="Orders", expect="shows:Kettle")], app.quick_look())
        self.assertIn("it was selected already", out.surprise)

    def test_a_slow_window_after_the_last_step_is_waited_for(self):
        app = fa.editor(lag=3)
        out = self.runner(app).run([S(do="click", target="File")], app.quick_look())
        self.assertEqual((app.now, out.records[0].changed), ("file", True))

    def test_an_error_dialog_is_a_surprise_even_if_the_expected_sign_came_true(self):
        app = fa.editor()
        app.screens = {**app.screens, "error": {"title": "Problem", "modal": "Problem", "controls": ["Text:The folder is read-only.", "Button:OK"]}}
        app.rules[("save", "enter File name")] = "error"
        steps = self.SAVE[:3] + [S(do="type", target="File name", text="x.txt", press_enter=True, expect="gone:File name")]
        out = self.runner(app).run(steps, app.quick_look())
        self.assertFalse(out.finished)
        self.assertIn("the dialog 'Problem' (The folder is read-only.) opened", out.surprise)
        app = fa.editor()
        out = self.runner(app).run(self.SAVE[:2] + [S(do="click", target="Save as...", expect="window:Save as")], app.quick_look())
        self.assertTrue(out.finished, "a dialog the plan asked for")

    def test_a_slow_change_is_waited_for_when_the_sign_was_there_already(self):
        app = fa.editor(lag=4)
        app.now = "file"
        out = self.runner(app).run([S(do="click", target="Save as...", expect="shows:Save as")], app.quick_look())
        self.assertEqual((app.now, out.records[0].changed), ("save", True))

    def test_a_sign_that_was_there_before_is_no_proof(self):
        app = fa.editor()
        out = self.runner(app).run([S(do="click", target="File", expect="shows:Bold")], app.quick_look())
        self.assertEqual((out.finished, out.records[0].proven), (True, False))
        out = self.runner(app).run([S(do="click", target="Bold", expect="shows:Bold")], app.quick_look())
        self.assertIn("nothing changed", out.surprise)

    def test_an_unexpected_dialog_stops_the_plan_and_says_what_is_there(self):
        app = fa.editor()
        app.rules[("save", "enter File name")] = "replace"
        out = self.runner(app).run(self.SAVE + [S(do="hotkey", keys=["ctrl", "p"])], app.quick_look())
        self.assertIn("did not come true", out.surprise)
        self.assertIn("Confirm Save As", out.surprise)
        self.assertNotIn("keys ctrl+p", app.did, "nothing is pressed into a dialog nobody planned for")

    def test_optional_steps_run_only_when_needed(self):
        steps = self.SAVE[:3] + [S(do="type", target="File name", text="C:\\x\\note.txt", press_enter=True),
                                 S(do="click", target="Yes", only_if="shows:Yes"), S(do="hotkey", keys=["ctrl", "b"])]
        ok = fa.quick_model(worked=0.9)
        app = fa.editor()
        out = self.runner(app, ok).run(steps, app.quick_look())
        self.assertTrue(out.finished, out.surprise)
        self.assertTrue(out.records[4].skipped)
        app = fa.editor()
        app.rules[("save", "enter File name")] = "replace"
        app.rules[("replace", "click Yes")] = "saved"
        out = self.runner(app, ok).run(steps, app.quick_look())
        self.assertIn("Yes", out.held_back, "replacing a file cannot be undone: the planner looks once more first")
        self.assertNotIn("click Yes", app.did)

    def test_the_run_stops_in_front_of_sending_and_does_it_only_as_a_first_step(self):
        app = fa.editor()
        out = self.runner(app).run([S(do="type", target="Text area", text="hi"), S(do="click", target="Send")], app.quick_look())
        self.assertIn("Send", out.held_back)
        self.assertNotIn("click Send", app.did)
        r = self.runner(app)
        r.drv.bridge.confirm = lambda kind, detail: True
        self.assertTrue(r.run([S(do="click", target="Send")], app.quick_look()).finished)
        self.assertIn("click Send", app.did)

    def test_the_quick_model_settles_doubts_only(self):
        app = fa.FakeApp({"a": {"title": "T", "controls": ["Button:Apply", "Button:Apply"]}, "b": {"title": "Fertig", "controls": ["Button:Next"]}},
                         {("a", "click Apply"): "b"}, "a")
        d2 = fa.quick_model(worked=0.9, pick="at (")
        out = self.runner(app, d2).run([S(do="click", target="Apply", expect="window:Done")], app.quick_look())
        self.assertTrue(out.finished, "another language, but the picture shows it worked")
        self.assertEqual(out.d2_calls, 2)
        app.now = "a"
        out = self.runner(app, fa.quick_model(worked=0.2, pick="at (")).run([S(do="click", target="Apply", expect="window:Done")], app.quick_look())
        self.assertIn("'window:Done' did not come true", out.surprise)

    def test_a_step_that_changes_nothing_is_reported_and_not_tried_forever(self):
        app = fa.editor()
        r = self.runner(app, fa.quick_model(worked=1.0))
        for _ in range(2):
            out = r.run([S(do="click", target="Bold", expect="shows:Bold is on")], app.quick_look())
            self.assertIn("nothing changed", out.surprise)
        out = r.run([S(do="click", target="Bold", expect="shows:Bold is on")], app.quick_look())
        self.assertIn("already failed twice", out.surprise)
        self.assertEqual(app.did.count("click Bold"), 2)

    def test_stop_pause_and_the_users_words_end_a_plan_between_steps(self):
        for kind in ("stop", "pause", "user"):
            app = fa.editor()
            r = self.runner(app)
            hit = lambda: len(app.did) >= 1  # noqa: E731
            if kind == "stop":
                r.drv._stop_check = hit
            elif kind == "pause":
                r.drv._pause_check = hit
            else:
                go = app.execute
                app.execute = lambda d, s: (r.drv.steer("in blue please"), go(d, s))[1]
            out = r.run(self.SAVE, app.quick_look())
            self.assertEqual((out.interrupted, len(app.did), len(out.left)), (kind, 1, 3))

    def test_what_the_field_really_holds_is_compared(self):
        self.assertEqual(pr.ProgramRunner._typed_wrong(S(do="type", text="12/03/2025"), "Typed 10 chars. Field now holds '12032025'."), "")
        self.assertIn("holds 'hel'", pr.ProgramRunner._typed_wrong(S(do="type", text="hello"), "Typed 5 chars. Field now holds 'hel'."))


class LoopTests(unittest.TestCase):
    def go(self, app, plans, verdicts=(CONFIRMED,), d2=None, goal="Write hello in the editor and save it", **kw):
        drv = fa.make_driver(app, d2, **kw)
        plans, verdicts = iter(plans), iter(verdicts)
        self.asked = []

        def plan(goal, snap, notes, hint, extra=""):
            self.asked.append((list(notes), extra))
            return usable(next(plans, None))[0]

        drv._plan_program = plan
        with patch("success_judge.SuccessJudge.judge", lambda s, snap, claim, ev: Verdict(next(verdicts), "r", "the title is missing")):
            return drv, drv.run_goal(goal)

    def test_one_plan_one_check_done(self):
        app = fa.editor()
        _, res = self.go(app, [PlanProgram(answer="steps", steps=RunnerTests.SAVE, done_after=True)])
        self.assertEqual((res.done, res.verdict, res.end_reason, res.steps), (True, "confirmed", "done", 4))
        self.assertEqual(len(self.asked), 1, "no second planner request when all went as planned")

    def test_a_surprise_goes_back_to_the_planner_with_the_facts(self):
        app = fa.editor()
        app.rules[("save", "enter File name")] = "replace"
        app.rules[("replace", "click No")] = "save"
        fix = PlanProgram(answer="steps", done_after=True, steps=[S(do="click", target="No", expect="window:Save as")])
        _, res = self.go(app, [PlanProgram(answer="steps", steps=RunnerTests.SAVE, done_after=True), fix])
        self.assertTrue(res.done)
        note = "\n".join(self.asked[1][0])
        self.assertIn("SURPRISE: type(File name", note)
        self.assertIn("Confirm Save As", note)

    def test_refuted_and_unsure_claims_go_on_and_an_unproven_finish_is_called_so(self):
        done = PlanProgram(answer="done", reason="looks done")
        _, res = self.go(fa.editor(), [done] * 4, [REFUTED, UNSURE, UNSURE])
        self.assertIn("DONE_REJECTED: the title is missing", "\n".join(self.asked[1][0]))
        self.assertIn("NOT_PROVEN", "\n".join(self.asked[2][0]))
        self.assertEqual((res.done, res.verdict), (True, "unsure"))
        self.assertIn("not everything could be confirmed", res.reason)

    def test_plans_that_move_nothing_end_honestly(self):
        app = fa.editor()
        _, res = self.go(app, [PlanProgram(answer="steps", steps=[S(do="click", target="Bold")])] * 12)
        self.assertEqual(res.end_reason, "stuck")
        self.assertIn("NO_PROGRESS", "\n".join(self.asked[-1][0]))
        self.assertLessEqual(len(self.asked), 6)

    def test_a_run_that_is_really_done_is_not_called_stuck(self):
        app = fa.editor()
        plans = [PlanProgram(answer="steps", steps=[S(do="click", target="File")])] + [PlanProgram(answer="steps", steps=[S(do="click", target="Bold")])] * 9
        _, res = self.go(app, plans, [CONFIRMED])
        self.assertEqual((res.done, res.verdict), (True, "confirmed"))

    def test_values_read_on_a_screen_come_back_to_the_planner_and_the_judge(self):
        app = fa.editor()
        app.screens = {**app.screens, "main": {**app.screens["main"], "controls": app.screens["main"]["controls"] + ["Text:Code of the kettle: K6378"]}}
        seen = []
        with patch("success_judge.SuccessJudge._facts", lambda s, *a: seen.append(list(s.read)) or ("", "")):
            drv = fa.make_driver(app)
            plans = iter([PlanProgram(answer="steps", noted="code of the kettle = K6378", steps=[S(do="click", target="File")]), PlanProgram(answer="done")])
            extras = []
            drv._plan_program = lambda g, s, n, h, extra="": extras.append(extra) or next(plans, None)
            drv.run_goal("Copy the code of the kettle")
        self.assertIn("NOTED (you read this on earlier screens of this run):\n- code of the kettle = K6378", extras[1])
        self.assertTrue(any("K6378" in t for t in seen[0]))

    def test_without_any_plan_the_step_by_step_loop_takes_over(self):
        drv = fa.make_driver(fa.editor())
        drv._plan_program = lambda *a, **k: None
        drv._run_goal_loop = MagicMock(return_value=SimpleNamespace(done=False, reason="max_steps", end_reason="max_steps", steps=0, elapsed_sec=0, skill="", history=[]))
        drv.run_goal("Do something")
        drv._run_goal_loop.assert_called_once()

    def test_giving_up_after_own_changes_is_looked_at_once_more(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp).resolve() / "phones.txt"
            f.write_text("Ann: 1", encoding="utf-8")
            seen = []

            def plan(goal, snap, notes, *_a):
                seen.append(list(notes))
                f.write_text("948: 1", encoding="utf-8")
                return PlanProgram(answer="cannot_do", reason="Ann is not in the file")

            drv = fa.make_driver(fa.editor())
            drv._plan_program = plan
            res = drv.run_goal(f"In {f} change the number of Ann to 948")
            self.assertEqual((res.end_reason, len(seen)), ("cannot_do", 2))
            self.assertIn("you changed phones.txt", seen[1][-1])
            self.assertIn("at the start of this run it held: 'Ann: 1'", drv._evidence_block(drv._goal))

    def test_a_missing_source_and_cannot_do(self):
        _, res = self.go(fa.editor(), [PlanProgram(answer="cannot_do", reason="there is no such menu")], goal="Open the zebra menu")
        self.assertEqual((res.done, res.end_reason), (False, "cannot_do"))
        with tempfile.TemporaryDirectory() as tmp:
            goal = f"Read the total in {tmp}\\gone.txt and write it to {tmp}\\answer.txt"
            _, res = self.go(fa.editor(), [PlanProgram(answer="steps", steps=[S(do="click", target="File")])] * 3, goal=goal)
        self.assertIn("gone.txt does not exist", res.reason)

    def test_endless_play_keeps_the_old_loop(self):
        drv = fa.make_driver(fa.editor())
        self.assertFalse(drv._programs_fit("play forever"))
        self.assertTrue(drv._programs_fit("Open the calculator"))
        drv.programs = False
        self.assertFalse(drv._programs_fit("Open the calculator"))

    def test_a_refused_approval_ends_the_run(self):
        app = fa.editor()
        _, res = self.go(app, [PlanProgram(answer="steps", steps=[S(do="click", target="Send")])], confirm_action=lambda k, d: False)
        self.assertEqual((res.done, res.end_reason), (False, "declined"))
        self.assertNotIn("click Send", app.did)

    def test_stopping_the_run_teaches_nothing_and_says_so(self):
        app = fa.editor()
        drv = fa.make_driver(app)
        drv._plan_program = lambda *a, **k: PlanProgram(answer="steps", steps=RunnerTests.SAVE)
        res = drv.run_goal("Write hello", stop_check=lambda: len(app.did) >= 2)
        self.assertEqual((res.done, res.end_reason, len(app.did)), (False, "cancelled", 2))
        self.assertEqual(drv.program_skills.skills, [])


class PredictorPlanTests(unittest.TestCase):
    def test_a_prepared_program_that_opens_an_app_fits_any_screen(self):
        from predictor import _kind, _opens_only

        prog = PlanProgram(answer="steps", steps=[S(do="launch_app", app="calc.exe"), S(do="type", text="1+1")])
        self.assertTrue(_opens_only(prog, "add one and one"))
        self.assertEqual((_kind(prog), _kind(PlanProgram(answer="done"))), ("launch_app", "done"))
        self.assertFalse(_opens_only(PlanProgram(answer="steps", steps=[S(do="click", target="A")]), "x"))


if __name__ == "__main__":
    unittest.main()
