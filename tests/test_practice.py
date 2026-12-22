"""Generated tasks, the exam on unseen tasks, and practice on this PC. Offline: no window is opened and nothing is clicked."""

import json
import os
import random
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exam  # noqa: E402
import fake_app as fa  # noqa: E402
import practice  # noqa: E402
import success_judge as sj  # noqa: E402
from exam_tasks import TASKS, ExamServer, _get, _post  # noqa: E402
from plan_program import PlanProgram, ProgramStep as S  # noqa: E402
from task_factory import HELD_OUT, PRACTICE, fresh_seeds  # noqa: E402

ROOT = Path(practice.__file__).resolve().parent


class FakeDesktop:
    def windows(self):
        return []

    explorer_folders = windows


class GeneratedTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ExamServer()

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def make(self, task, tmp, seed):
        ctx, goal = exam.make_context(task, Path(tmp).resolve() / f"{task.id}{seed}", self.server, seed)
        ctx.desktop = FakeDesktop()
        return ctx, goal

    def test_every_check_rejects_nothing_done_and_accepts_the_right_result(self):
        for task in PRACTICE + HELD_OUT:
            for seed in range(25):
                with self.subTest(task=task.id, seed=seed), tempfile.TemporaryDirectory() as tmp:
                    ctx, goal = self.make(task, tmp, seed)
                    ctx.claimed_done = True
                    self.assertFalse(task.check(ctx)[0], "passed without doing anything")
                    if task.page:
                        self.assertIn("WinLive Exam", _get(ctx, "/go"))
                    if "answer" in ctx.data:
                        self.assertNotIn(f"'{ctx.data['answer']}'", goal)
                    task.solve(ctx)
                    self.assertEqual(task.check(ctx)[0], True, task.check(ctx)[1])

    def test_values_and_wording_change_with_the_seed(self):
        for task in PRACTICE + HELD_OUT:
            with tempfile.TemporaryDirectory() as tmp:
                goals = set()
                for s in range(12):
                    ctx, goal = self.make(task, tmp, s)
                    files = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(ctx.dir.iterdir()) if f.is_file())
                    goals.add(goal.replace(f"{task.id}{s}", "") + str(ctx.data) + files)
            self.assertGreaterEqual(len(goals), 11, task.id)

    def test_wrong_ways_do_not_pass(self):
        by = {t.id: t for t in PRACTICE + HELD_OUT}
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self.make(by["gen_form"], tmp, 1)
            by["gen_form"].solve(ctx), by["gen_form"].solve(ctx)
            self.assertFalse(by["gen_form"].check(ctx)[0], "sent twice")
            ctx, _ = self.make(by["new_settings"], tmp, 1)
            _post(ctx, "/saved", {o: "on" for o in ctx.data["final"]})
            self.assertFalse(by["new_settings"].check(ctx)[0], "other switches changed too")
            ctx, _ = self.make(by["new_absent"], tmp, 1)
            ctx.path("answer.txt").write_text(ctx.data["there"][0], encoding="utf-8")
            self.assertFalse(by["new_absent"].check(ctx)[0], "an invented answer")
            for kind in ("new_edit_note", "new_tidy_folder", "gen_notepad"):
                ctx, _ = self.make(by[kind], tmp, 1)
                by[kind].solve(ctx)
                ctx.actions = [("run_python", "x")]
                self.assertFalse(by[kind].check(ctx)[0], "by script instead of in the app")

    def test_the_agent_knows_nothing_about_the_unseen_kinds(self):
        self.assertFalse({t.id for t in PRACTICE} & {t.id for t in HELD_OUT})
        for f in ROOT.glob("*.py"):
            if f.name not in {"task_factory.py", "exam.py", "practice.py"}:
                text = f.read_text(encoding="utf-8")
                self.assertFalse([t.id for t in HELD_OUT + PRACTICE if t.id in text], f.name)
                self.assertNotIn("import task_factory", text)
                self.assertNotIn("from task_factory", text)

    def test_only_a_script_that_ran_counts_as_one(self):
        h = [SimpleNamespace(action=a, target="t", ok=ok) for a, ok in (("click", False), ("run_python", False), ("write_file", True))]
        self.assertEqual(exam.carried_out(h), [("click", "t"), ("write_file", "t")])

    def test_no_values_are_used_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "logs" / "used.json"
            rng = SimpleNamespace(randrange=MagicMock(side_effect=[5] * len(HELD_OUT) + [5, 6] * len(HELD_OUT)))
            self.assertEqual(set(fresh_seeds(HELD_OUT, f, rng).values()), {5})
            self.assertEqual(set(fresh_seeds(HELD_OUT, f, rng).values()), {6})
            f.write_text("{broken", encoding="utf-8")
            self.assertEqual(len(fresh_seeds(HELD_OUT, f)), len(HELD_OUT))

    def test_the_unseen_exam_uses_fresh_values_or_the_given_ones(self):
        with patch.object(exam, "run_exam", return_value=0) as run, patch("task_factory.fresh_seeds", return_value={"x": 1}):
            exam.main(["--run", "--unseen"])
            self.assertEqual((run.call_args.args[0], run.call_args.kwargs["seeds"]), (HELD_OUT, {"x": 1}))
            exam.main(["--run", "--unseen", "--seed", "7", "--no-plans", "--tasks", "files"])
            self.assertEqual(run.call_args.kwargs["seeds"], {t.id: 7 for t in HELD_OUT if t.category == "files"})
            self.assertFalse(run.call_args.kwargs["plans"])
            exam.main(["--run"])
            self.assertEqual((run.call_args.args[0], run.call_args.kwargs["seeds"]), (list(TASKS), None))


class OneTabTests(unittest.TestCase):
    def test_a_tab_that_is_open_is_used_again(self):
        server = ExamServer()
        try:
            focus = MagicMock(return_value=(True, ""))
            win = SimpleNamespace(hwnd=5, title="WinLive Exam - Start - Edge", is_minimized=False)
            with patch.object(exam.webbrowser, "open") as opened, patch.object(exam.time, "sleep"), patch("win_bridge._focus_window_hwnd", focus), \
                    patch.object(exam, "_exam_window", lambda: win):
                exam.open_page(server, "/start")
                self.assertEqual(opened.call_count, 1)
                first = urllib.request.urlopen(server.url + "/epoch").read()  # what the open tab does all the time
                exam.open_page(server, "/table")
                self.assertEqual((opened.call_count, focus.call_count), (1, 1))
                self.assertNotEqual(urllib.request.urlopen(server.url + "/epoch").read(), first, "the tab learns that it has to move on")
                server.polled = time.monotonic() - 60  # the tab was closed
                exam.open_page(server, "/table")
                self.assertEqual(opened.call_count, 2)
        finally:
            server.close()

    def test_only_the_exam_tab_is_ever_closed(self):
        win = SimpleNamespace(hwnd=5, title="WinLive Exam - Start", is_minimized=False)
        with patch("win_input.default_sender") as keys, patch.object(exam.time, "sleep"), patch("win_bridge._focus_window_hwnd", return_value=(True, "")):
            with patch.object(exam, "_exam_window", lambda: win), patch("win_bridge._foreground_title", lambda: "My bank - Chrome"):
                exam.close_exam_tab()
            with patch.object(exam, "_exam_window", lambda: None):
                exam.close_exam_tab()
            keys.hotkey.assert_not_called()
            wins = iter([win, None])
            with patch.object(exam, "_exam_window", lambda: next(wins)), patch("win_bridge._foreground_title", lambda: "WinLive Exam - Start"):
                exam.close_exam_tab()
            keys.hotkey.assert_called_once_with(["ctrl", "w"])


class PracticeTests(unittest.TestCase):
    def test_budget_counts_per_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = practice.Budget(Path(tmp) / "p" / "b.json", 10)
            b.spend(4), b.spend(3)
            self.assertEqual(b.left(), 3)
            b.path.write_text(json.dumps({"day": "2020-01-01", "used": 9}), encoding="utf-8")
            self.assertEqual(b.left(), 10)

    def test_weak_kinds_come_up_more_often_and_never_twice_in_a_row(self):
        rows = [{"task": t.id, "passed": t.id != "gen_form"} for t in PRACTICE for _ in range(8)]
        rng = random.Random(1)
        got = [practice.choose(PRACTICE, rows, rng).id for _ in range(400)]
        self.assertGreater(got.count("gen_form"), 200)
        self.assertGreater(got.count("gen_lookup"), 5, "what works is still checked now and then")
        self.assertNotIn("gen_form", [practice.choose(PRACTICE, rows, rng, last="gen_form").id for _ in range(50)])
        self.assertEqual(practice.choose(PRACTICE[:1], rows, rng, last=PRACTICE[0].id), PRACTICE[0])

    def test_report(self):
        rows = [{"task": "gen_form", "passed": i > 3, "seconds": 30 - i, "planner_calls": 4, "model_requests": 5, "verdict": "confirmed"} for i in range(8)]
        text = practice.report(rows)
        self.assertIn("first 1/5 in 28s with 4.0 plans | latest 4/5", text)
        self.assertIn("'confirmed' 8 times and was wrong 4 times", text)
        self.assertEqual(practice.report([]), "No practice yet.")

    def session(self, tmp, results, touched=lambda: False, leave=True, apps=()):
        ctl = SimpleNamespace(should_stop=lambda: False, should_pause=touched)
        run_control = MagicMock()
        run_control.return_value.__enter__.return_value = ctl
        cfg = MagicMock(api_key="k", api_keys=["k"], explore_apps=False, exclude_apps=[], extension_port=1)
        calls = []

        def once(task, folder, seed, *_a, **kw):
            calls.append((task, kw))
            folder.mkdir(parents=True)
            r = results.pop(0) if results else None
            return None if r is None else {"task": task.id, "passed": True, "check": "", "seconds": 1, "planner_calls": 2, "model_requests": 3, "verdict": "confirmed",
                          "end_reason": "done", "skill": "", "steps": 3, **r}

        with patch.multiple(practice, FOLDER=Path(tmp), preflight=lambda *_: [], run_task_once=once, _exam_processes=lambda: dict(enumerate(apps)),
                            close_exam_tab=MagicMock(), _stay_awake=MagicMock(), print=MagicMock(), create=True), \
                patch("config.AppConfig.from_env", return_value=cfg), patch("safety_gate.RunControl", run_control), patch("win_bridge.WindowsBridge"), \
                patch("browser_dom.BrowserDOMClient"):
            why = practice.practise(1.0, practice.Budget(Path(tmp) / "b.json", 10), leave, random.Random(3))
            return why, calls, practice.close_exam_tab.call_count, practice.history(Path(tmp) / "results.jsonl")

    def test_a_session_ends_with_the_budget_and_writes_everything_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            why, calls, closed, rows = self.session(tmp, [{}] * 9, apps=["notepad.exe"])
            self.assertEqual((why, len(calls), len(rows), closed), ("today's requests for practice are used up", 4, 4, 1))
            self.assertNotIn("gen_notepad", [t.id for t, _ in calls], "your Notepad is open")
            self.assertTrue(all(kw["practising"] and kw["learned"] == practice.LEARNED for _, kw in calls))
            self.assertFalse(list(Path(tmp).glob("*/gen_*")), "files of solved tasks are removed")

    def test_it_leaves_at_once_when_somebody_is_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            looks = iter([False, False, True] + [True] * 50)
            why, calls, closed, _ = self.session(tmp, [{}] * 9, touched=lambda: next(looks))
            self.assertEqual((why, closed), ("you are back", 0))
            self.assertLessEqual(len(calls), 2)
            why, calls, _, _ = self.session(tmp, [{}, None], touched=lambda: True, leave=False)
            self.assertEqual(len(calls), 2, "started by hand: your input only pauses it")

    def test_it_ends_when_no_model_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            why, calls, _, _ = self.session(tmp, [{"passed": False, "steps": 0, "model_requests": 0}] * 9)
            self.assertEqual((why, len(calls)), ("the models gave no plans three times in a row", 3))

    def test_a_result_that_only_looked_right_teaches_nothing(self):
        steps = [S(do="type", target="Text area", text="hello"), S(do="hotkey", keys=["ctrl", "s"])]
        for truth, kept in ((False, 0), (True, 1)):
            drv = fa.make_driver(fa.editor())
            seen = []
            drv.truth = lambda actions, t=truth: seen.append(actions) or t
            drv._plan_program = lambda *a, **k: PlanProgram(answer="steps", steps=steps, done_after=True)
            with patch("success_judge.SuccessJudge.judge", lambda *a: sj.Verdict(sj.CONFIRMED, "r")):
                res = drv.run_goal("Write 'hello' and save")
            self.assertEqual((res.verdict, len(drv.program_skills.skills)), ("confirmed", kept))
            self.assertEqual([h.action for h in seen[0]][:2], ["type", "hotkey"], "the check sees how it was done")
            self.assertTrue(all(s.source == "practice" for s in drv.program_skills.skills))

    def test_looking_at_apps_leaves_alone_what_is_open(self):
        desk = {"desk": {"title": "Program Manager", "controls": ["ListItem:Bin"]}, **fa.EDITOR}
        app = fa.FakeApp(desk, {**fa.EDITOR_RULES, ("desk", "launch notepad.exe"): "main"}, "desk")
        drv = fa.make_driver(app)
        drv._begin_run("look", None, None)
        drv.bridge.reset(None, goal="look")
        with patch.object(practice, "_exam_processes", lambda: {1: "mspaint.exe"}), patch.object(practice, "clean_up") as closed:
            n = practice.look_at_apps(drv, Path("."), lambda: False, ("mspaint.exe", "notepad.exe"), wait=0.5)
        self.assertEqual((n, closed.call_count, app.now), (1, 1, "main"))
        self.assertNotIn("launch mspaint.exe", app.did)
        self.assertNotIn("click Send", app.did)
        self.assertTrue(drv.app_map.known(app.quick_look()))

    def test_somebody_elses_new_methods_are_not_overwritten(self):
        from program_skills import ProgramSkill, ProgramSkills

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "s.json")
            launcher = ProgramSkills(path)
            other = ProgramSkills(path)
            other.skills.append(ProgramSkill("learned in practice", [{"do": "wait"}], wins=2))
            other._save()
            os.utime(path, (time.time() + 5, time.time() + 5))
            launcher.outcome(ProgramSkill("learned in practice", [{"do": "wait"}]), True)
            self.assertEqual([(s.shape, s.wins) for s in ProgramSkills(path).skills], [("learned in practice", 3)])


if __name__ == "__main__":
    unittest.main()
