"""The final check, the app map, saved methods and the first look at unknown apps. Offline."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fake_app as fa  # noqa: E402
import program_runner as pr  # noqa: E402
import program_skills as psk  # noqa: E402
import success_judge as sj  # noqa: E402
from app_map import AppMap, keepable  # noqa: E402
from explore import Explorer  # noqa: E402
from plan_program import PlanProgram, ProgramStep as S  # noqa: E402
from program_skills import ProgramSkills  # noqa: E402
from success_judge import CONFIRMED, REFUTED, UNSURE  # noqa: E402

pr.APPEAR = 0.4
pr.PATIENCE = {k: 0.4 for k in pr.PATIENCE}
SAVE = [S(do="type", target="Text area", text="hello"), S(do="click", target="File", role="MenuItem", expect="shows:Save as..."),
        S(do="click", target="Save as..."), S(do="type", target="File name", text="C:\\x\\note.txt", press_enter=True, expect="window:note.txt")]
GOAL = "Write 'hello' in the editor and save it as C:\\x\\note.txt"


class JudgeTests(unittest.TestCase):
    def judge(self, answer, ratings, goal=GOAL, reqs=("'hello' is written in the editor", "it is saved as C:\\x\\note.txt"), app=None):
        app = app or fa.editor(start="saved")
        d2 = fa.quick_model(worked=lambda q: next(ratings_iter))
        drv = fa.make_driver(app, d2)
        drv._begin_run(goal, None, None)
        drv._contract.checks.clear()  # the measured checks have their own tests
        j = sj.SuccessJudge(drv, goal)
        j.requirements = list(reqs)
        j._ready.set()
        ratings_iter = iter(list(ratings) * 9)
        app.fields[("saved", "Text area")] = "hello"
        snap = app.quick_look()
        prompts = []

        def ask(contents, parse, **kw):
            prompts.append(contents[-1])
            return sj.JudgeAnswer.model_validate(answer) if answer is not None else None

        drv._generate_first = ask
        drv._get_genai = lambda: (None, type("T", (), {"Part": type("P", (), {"from_bytes": staticmethod(lambda **k: "img")})}))
        v = j.judge(snap, "all done", ["type(Text area 'hello'): Field now holds 'hello'."])
        return j, v, prompts

    BOTH = {"findings": [{"number": 1, "met": "yes", "evidence": "Field now holds 'hello'"}, {"number": 2, "met": "yes", "evidence": "note.txt - Demo Editor"}]}

    def test_proof_that_exists_and_a_second_model_that_agrees_confirm(self):
        _, v, prompts = self.judge(self.BOTH, [0.9])
        self.assertEqual(v.outcome, CONFIRMED)
        self.assertIn("CLAIM of the agent (not evidence)", prompts[0])

    def test_invented_proof_and_disagreement_are_not_enough(self):
        fake = {"findings": [{"number": 1, "met": "yes", "evidence": "The document was e-mailed to Bob"}, self.BOTH["findings"][1]]}
        self.assertEqual(self.judge(fake, [0.7])[1].outcome, UNSURE)
        self.assertEqual(self.judge(self.BOTH, [0.1])[1].outcome, UNSURE, "decision-2 does not see it")
        claim = {"findings": [{"number": 1, "met": "yes", "evidence": "all done"}, self.BOTH["findings"][1]]}
        self.assertEqual(self.judge(claim, [0.7])[1].outcome, UNSURE, "the agent's own claim is no proof")
        only_one = {"findings": [self.BOTH["findings"][0]]}
        self.assertEqual(self.judge(only_one, [0.99])[1].outcome, UNSURE, "a requirement nobody spoke about")

    def test_a_requirement_that_is_not_met_refutes_but_cannot_trap_the_agent(self):
        no = {"findings": [self.BOTH["findings"][0], {"number": 2, "met": "no", "evidence": ""}], "missing": "the file has another name"}
        j, v, _ = self.judge(no, [0.3])
        self.assertEqual((v.outcome, v.missing), (REFUTED, "the file has another name"))
        snap = fa.editor(start="saved").quick_look()
        with patch.object(j, "_rate", return_value=[0.3, 0.3]):
            self.assertEqual([j.judge(snap, "x", []).outcome for _ in range(2)], [REFUTED, UNSURE])
        self.assertEqual(self.judge(no, [0.95])[1].outcome, UNSURE, "the two models contradict each other")

    def test_without_the_second_opinion_nothing_is_confirmed_by_a_picture_alone(self):
        self.assertEqual(self.judge(None, [0.99])[1].outcome, UNSURE)
        self.assertEqual(self.judge(None, [0.1])[1].outcome, REFUTED)

    def test_a_failing_measured_check_needs_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            goal = f"Write only the code to {tmp}\\answer.txt"
            drv = fa.make_driver(fa.editor())
            drv._begin_run(goal, None, None)
            j = sj.SuccessJudge(drv, goal)
            with patch.object(j, "_second_opinion") as asked:
                v = j.judge(fa.editor().quick_look(), "done", [])
            self.assertEqual(v.outcome, REFUTED)
            asked.assert_not_called()

    def test_requirements_stay_with_the_request(self):
        got = sj.grounded(["The total 451 is in the file", "The total 999 is in the file", "A summary was mailed to the manager"], "Write the total 451 to the file")
        self.assertEqual(got, ["The total 451 is in the file"])
        self.assertTrue(sj.is_simple("Open the calculator"))
        self.assertFalse(sj.is_simple("Open the calculator and compute 3 x 4"))
        self.assertTrue(sj.evidence_found("13981", "Affichage est 13\u202f981"))
        self.assertFalse(sj.evidence_found("398", "13981"))


def run_plan(app, steps, app_map=None, goal=GOAL):
    drv = fa.make_driver(app)
    if app_map is not None:
        drv.app_map = app_map
    drv._begin_run(goal, None, None)
    drv.bridge.reset(None, goal=goal)
    return drv, pr.ProgramRunner(drv, goal, app_map=drv.app_map, on_record=drv.app_map.record).run(steps, app.quick_look())


class AppMapTests(unittest.TestCase):
    def test_a_control_behind_menus_is_reached_by_what_was_learned(self):
        m = AppMap()
        run_plan(fa.editor(), [S(do="click", target="File"), S(do="click", target="Export")], m)
        app = fa.editor()
        app.rules[("export", "click As page")] = "saved"
        _, out = run_plan(app, [S(do="click", target="As page", expect="window:note.txt")], m)
        self.assertTrue(out.finished, out.surprise)
        self.assertEqual(app.did, ["click File", "click Export", "click As page"])
        self.assertEqual(out.d2_calls, 0)

    def test_failures_and_what_worked_instead_reach_the_planner(self):
        m = AppMap()
        app = fa.editor()
        run_plan(app, [S(do="click", target="Bold", expect="shows:Save as...")], m)
        run_plan(app, [S(do="click", target="File", expect="shows:Save as...")], m)
        text = m.hints(fa.editor().quick_look(), "save the document")
        self.assertIn("click 'Bold': nothing happens (1 of 1 times); what worked instead: click 'File'", text)
        self.assertIn("click 'File' shows Save as..., Export, Print", text)

    def test_a_navigation_list_is_learned_without_keeping_its_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "map.db")
            m = AppMap(path)
            screens = {"home": {"title": "Settings", "controls": ["ListItem:Bluetooth", "ListItem:Aunt Mary", "Edit:Find"]},
                       "bt": {"title": "Settings", "controls": ["ListItem:Bluetooth*", "ListItem:Aunt Mary", "Edit:Find", "Button:Add device", "Button:More devices"]}}
            rules = {("home", "click Bluetooth"): "bt"}
            run_plan(fa.FakeApp(screens, rules, "home"), [S(do="click", target="Bluetooth")], m)
            app = fa.FakeApp(screens, rules, "home")
            _, out = run_plan(app, [S(do="click", target="Add device")], m)
            self.assertEqual(app.did, ["click Bluetooth", "click Add device"])
            self.assertIn("click 'Bluetooth' shows Add device", m.hints(fa.FakeApp(screens, rules, "home").quick_look(), "x"))
            m.close()
            raw = Path(path).read_bytes()
            self.assertNotIn(b"Bluetooth", raw)
            self.assertNotIn(b"Mary", raw)

    def test_a_notice_on_the_learned_way_may_be_missing_next_time(self):
        m = AppMap()
        screens = {"a": {"title": "Shop", "controls": ["TabItem:Orders", "TabItem:Stock", "Button:Help"]},
                   "ad": {"title": "News", "modal": "News", "controls": ["Button:Not now", "Button:More news"]},
                   "s": {"title": "Shop", "controls": ["TabItem:Orders", "TabItem:Stock", "Button:Help", "Edit:Search"]}}
        first = fa.FakeApp(screens, {("a", "click Stock"): "ad", ("ad", "click Not now"): "s"}, "a")
        run_plan(first, [S(do="click", target="Stock", expect="window:News"), S(do="click", target="Not now")], m)
        again = fa.FakeApp(screens, {("a", "click Stock"): "s"}, "a")
        _, out = run_plan(again, [S(do="type", target="Search", text="kettle")], m, goal="find the kettle")
        self.assertTrue(out.finished, out.surprise)
        self.assertEqual(again.did, ["click Stock", "type Search: kettle"])

    def test_a_wrong_guess_leaves_no_bad_mark(self):
        m = AppMap()
        run_plan(fa.editor(), [S(do="click", target="File", expect="window:Archive")], m)
        text = m.hints(fa.editor().quick_look(), "x")
        self.assertIn("click 'File' shows Save as..., Export, Print", text)
        self.assertNotIn("nothing happens", text)
        self.assertNotIn("does not work", text)

    def test_nothing_private_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "map.db")
            m = AppMap(path, private_apps=["WhatsApp"])
            run_plan(fa.editor(), SAVE, m)
            names = [keepable(e) for e in fa.controls("Button:Open", "ListItem:Mum", "Button:bob@x.com", "Button:Order 48213", "TabItem:taxes.xlsx", "Edit:Name=Bob")]
            self.assertEqual(names, ["Open", "", "", "", "", "Name"])
            private = fa.FakeApp({"s": {"title": "WhatsApp", "controls": ["Button:A", "Button:B", "Button:C"]}}, {}, "s", process="whatsapp.exe")
            run_plan(private, [S(do="click", target="A")], m)
            self.assertTrue(m.known(private.quick_look()), "never explored either")
            m.close()
            raw = Path(path).read_bytes().lower()
            for secret in (b"hello", b"note.txt", b"whatsapp"):
                self.assertNotIn(secret, raw)

    def test_a_route_never_goes_through_a_risky_button(self):
        m = AppMap()
        app = fa.editor()
        app.rules[("main", "click Send")] = "export"
        drv = fa.make_driver(app, confirm_action=lambda *_: True)
        drv._begin_run("x", None, None)
        drv.bridge.reset(None, goal="x")
        pr.ProgramRunner(drv, "x", app_map=m, on_record=m.record).run([S(do="click", target="Send")], app.quick_look())
        self.assertEqual(m.route_to(fa.editor().quick_look(), ["As picture"]), [])


class MethodTests(unittest.TestCase):
    def test_a_method_is_trusted_after_two_confirmed_runs_and_fits_new_values(self):
        book = ProgramSkills()
        for i in range(2):
            self.assertIsNone(book.match(GOAL))
            _, out = run_plan(fa.editor(), SAVE)
            self.assertEqual(book.learn(GOAL, out.records), "")
        sk, steps = book.match("Write 'good night' in the editor and save it as D:\\y\\other.txt")
        self.assertEqual((sk.wins, steps[0].text, steps[3].text), (2, "good night", "D:\\y\\other.txt"))
        self.assertIn("other.txt", steps[3].expect + "other.txt")
        self.assertIsNone(book.match("Write 'x' in the editor and mail it"))
        self.assertIn("METHOD THAT WORKED for a similar request", book.hint("Write 'x' in the editor and save it as page"))
        book.outcome(sk, False)
        self.assertIsNone(book.match(GOAL), "one failure: a suggestion again")
        book.outcome(sk, False), book.outcome(sk, False)
        self.assertTrue(sk.retired)
        self.assertEqual(book.hint(GOAL), "")

    def test_names_without_quotes_become_values_and_ordinary_words_do_not(self):
        form = {"f": {"title": "Room booking", "controls": ["Edit:Name", "Edit:People", "Edit:Room", "Button:Keep"]},
                "k": {"title": "Kept", "controls": ["Button:New", "Button:Print"]}}
        book = ProgramSkills()
        for who, n, room in (("Lena Brandt", "7", "Maple"), ("Omar Haddad", "12", "Cedar")):
            goal = f"Book the {room} room for {n} people under the name {who}. Do it once."
            app = fa.FakeApp(form, {("f", "click Keep"): "k"}, "f")
            _, out = run_plan(app, [S(do="type", target="Name", text=who), S(do="type", target="People", text=n), S(do="type", target="Room", text=room),
                                    S(do="click", target="Keep", expect="window:Kept")], goal=goal)
            self.assertEqual(book.learn(goal, out.records), "")
        self.assertEqual(len(book.skills), 1)
        _, steps = book.match("Book the Willow Hall room for 5 people under the name Zoé d'Arc. Do it once.") or (None, [])
        self.assertEqual([s.text for s in steps], ["Zoé d'Arc", "5", "Willow Hall", ""] if steps else None)
        self.assertIsNone(book.match("Book the biggest free room for 5 people under the name Zoé. Do it once."), "'biggest free' has to be worked out")
        self.assertIsNone(book.match("Cancel the Maple room for 5 people under the name Zoé. Do it once."))
        self.assertTrue(all(psk._NAME_RE.fullmatch(v) for v in ("22:15", "K1234", "Jean de la Tour", "24,90")))
        self.assertFalse(any(psk._NAME_RE.fullmatch(v) for v in ("a poem", "the cheapest one", "hello")))
        pdf = ProgramSkills()
        for name in ("bilan_267", "bilan_301"):
            goal = f"Write hello and save it as {name}"
            _, out = run_plan(fa.editor(), SAVE[:3] + [S(do="type", target="File name", text=name + ".txt", press_enter=True)], goal=goal)
            self.assertEqual(pdf.learn(goal, out.records), "")
        got = pdf.match("Write hello and save it as report_9")
        self.assertEqual(got[1][3].text if got else None, "report_9.txt")

    def test_answers_read_during_the_run_are_never_kept(self):
        _, out = run_plan(fa.editor(), [S(do="type", target="Text area", text="the code is X58588")], goal="Copy the code into the editor")
        self.assertIn("types something the request does not say", ProgramSkills().learn("Copy the code into the editor", out.records))
        steps = SAVE[:3] + [S(do="type", target="File name", text="minutes.txt", press_enter=True)]
        _, out = run_plan(fa.editor(), steps, goal="Write 'hello' and save it as minutes")
        self.assertEqual(ProgramSkills().learn("Write 'hello' and save it as minutes", out.records), "", "an ending is not an answer")

    def test_the_loop_learns_only_from_confirmed_runs_then_works_without_the_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "skills.json")
            asked = []

            def go(verdict):
                drv = fa.make_driver(fa.editor(), program_skills_path=path)
                drv._plan_program = lambda *a, **k: asked.append(1) or PlanProgram(answer="steps", steps=SAVE, done_after=True)
                with patch("success_judge.SuccessJudge.judge", lambda *a: sj.Verdict(verdict, "r")):
                    return drv.run_goal(GOAL)

            go(UNSURE)
            self.assertEqual(ProgramSkills(path).skills, [])
            self.assertEqual([go(CONFIRMED).skill for _ in range(2)], ["learned", "learned"])
            n = len(asked)
            res = go(CONFIRMED)
            self.assertEqual((res.skill, res.done, len(asked) - n), ("replayed", True, 0), "no planner request at all")
            self.assertEqual(ProgramSkills(path).skills[0].wins, 3)

    def test_a_method_stops_before_sending_and_that_is_not_a_failure(self):
        goal = "Write 'hello' and send it"
        steps = [S(do="type", target="Text area", text="hello"), S(do="click", target="Send", expect="gone:Send")]
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "skills.json")
            screens = {**fa.EDITOR, "sent": {"title": "Sent - Demo Editor", "controls": ["MenuItem:File", "Button:Bold"]}}
            asked = []
            for want in ("learned", "learned", "replayed"):
                app = fa.FakeApp(screens, {("main", "click Send"): "sent"}, "main")
                drv = fa.make_driver(app, program_skills_path=path, confirm_action=lambda *_: True)
                plans = iter([PlanProgram(answer="steps", steps=steps, done_after=True)] * (want == "learned") + [
                    PlanProgram(answer="steps", steps=steps[1:], done_after=True)])
                drv._plan_program = lambda *a, **k: asked.append(want) or next(plans, None)
                with patch("success_judge.SuccessJudge.judge", lambda *a: sj.Verdict(CONFIRMED, "r")):
                    res = drv.run_goal(goal)
                self.assertEqual((res.skill, app.did), (want, ["type Text area: hello", "click Send"]))
            self.assertEqual(asked.count("replayed"), 1, "one last look before sending")
            self.assertEqual((ProgramSkills(path).skills[0].wins, ProgramSkills(path).skills[0].fails), (3, 0))

    def test_a_method_that_no_longer_fits_hands_over_to_the_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "skills.json")
            book = ProgramSkills(path)
            for _ in range(2):
                book.learn(GOAL, run_plan(fa.editor(), SAVE)[1].records)
            app = fa.editor()
            app.screens = {**app.screens, "file": {**app.screens["file"], "controls": ["MenuItem:File", "MenuItem:Store"]}}
            app.rules[("file", "click Store")] = "save"
            drv = fa.make_driver(app, program_skills_path=path)
            seen = []
            drv._plan_program = lambda goal, snap, notes, *a: seen.append(notes) or PlanProgram(
                answer="steps", done_after=True, steps=[S(do="click", target="Store"), SAVE[3]])
            with patch("success_judge.SuccessJudge.judge", lambda *a: sj.Verdict(CONFIRMED, "r")):
                res = drv.run_goal(GOAL)
            self.assertEqual((res.done, res.skill), (True, "replay_failed"))
            self.assertIn("SURPRISE", "\n".join(seen[0]))
            self.assertIsNone(ProgramSkills(path).match(GOAL))

    def test_an_unreadable_file_is_no_reason_to_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.json"
            p.write_text("{broken", encoding="utf-8")
            self.assertEqual(ProgramSkills(str(p)).skills, [])
            db = Path(tmp) / "m.db"
            db.write_bytes(b"this is not a database at all" * 50)
            m = AppMap(str(db))
            run_plan(fa.editor(), [S(do="click", target="File")], m)
            m.close()
            again = AppMap(str(db))
            self.assertEqual(again.stats()["moves"], 1, "a new map was started in its place")
            again.close()
            self.assertEqual(len(list(Path(tmp).glob("m.db.broken*"))), 1, "the damaged one is set aside, not deleted")


class ExploreTests(unittest.TestCase):
    def look(self, app, stop=lambda: False):
        drv = fa.make_driver(app)
        drv._begin_run("x", None, None)
        drv.bridge.reset(None, goal="x")
        ex = Explorer(drv, drv.app_map)
        snap = app.quick_look()
        return drv.app_map, ex, snap, ex.look_around(snap, stop)

    def test_menus_are_opened_noted_and_closed_again(self):
        app = fa.editor()
        m, ex, snap, n = self.look(app)
        self.assertGreaterEqual(n, 3)
        self.assertEqual(app.now, "main")
        self.assertNotIn("click Send", app.did)
        self.assertEqual([s.target for s in m.route_to(snap, ["Save as"]) or m.route_to(snap, ["Save as..."])], ["File"])
        self.assertTrue(m.known(snap))
        self.assertFalse(ex.wanted(snap, True))

    def test_it_stops_when_the_plan_is_ready_or_something_stays_open(self):
        app = fa.editor()
        self.look(app, stop=lambda: len(app.did) >= 2)
        self.assertEqual(app.did, ["click File", "keys esc"])
        app = fa.editor()
        del app.rules[("file", "keys esc")]
        _, _, _, n = self.look(app)
        self.assertEqual((n, app.did.count("keys esc")), (1, 3))

    def test_only_unknown_apps_the_task_opened(self):
        drv = fa.make_driver(fa.editor())
        ex = Explorer(drv, drv.app_map)
        self.assertTrue(ex.wanted(fa.editor().quick_look(), True))
        self.assertFalse(ex.wanted(fa.editor().quick_look(), False), "the user's own window")
        self.assertFalse(ex.wanted(fa.editor(start="save").quick_look(), True), "a dialog")
        web = fa.FakeApp({"s": {"title": "Shop - Google Chrome", "controls": ["MenuItem:File", "Button:A", "Button:B", "Button:C", "Button:D"]}}, {}, "s")
        self.assertFalse(ex.wanted(web.quick_look(), True))
        risky = fa.controls("MenuItem:Delete account", "MenuItem:Log out", "MenuItem:New", "MenuItem:View", "Button:Pay now")
        snap = fa.editor().quick_look().model_copy(update={"elements": risky})
        self.assertEqual([e.name for e in ex.openers(snap)], ["View"])


class SmallThingsTests(unittest.TestCase):
    def test_checks_that_only_repeat_a_file_name_are_not_taken(self):
        from goal_contract import Contract

        c = Contract.from_goal("Read C:\\d\\visits.csv, remove empty lines and save it as C:\\d\\clean.csv with the header 'date,name'")
        spec = {"kind": "file_text", "mode": "contains"}
        got = c.add_planner_checks([{**spec, "path": "C:\\d\\clean.csv", "expect": "clean.csv"}, {**spec, "path": "C:\\d\\visits.csv", "expect": "date,name"},
                                    {**spec, "path": "C:\\d\\clean.csv", "expect": "date,name"}])
        self.assertEqual([(x.path, x.expect) for x in got], [("C:\\d\\clean.csv", "date,name")])

    def test_of_scripts_that_were_tried_until_right_only_the_last_is_kept(self):
        from plan_program import ProgramStep
        from program_runner import StepRecord
        from program_skills import ProgramSkills

        with tempfile.TemporaryDirectory() as tmp:
            sk = ProgramSkills(str(Path(tmp) / "s.json"))
            why = sk.learn("sort the list", [StepRecord(ProgramStep(do="run_python", text=t), True, changed=True) for t in ("a()", "b()", "c()")])
            self.assertEqual((why, [s["text"] for s in sk.skills[0].steps]), ("", ["c()"]))


if __name__ == "__main__":
    unittest.main()
