"""Proves the exam itself: every check rejects an unsolved task and accepts a scripted correct solution."""

from __future__ import annotations

import tempfile
import unittest
import unittest.mock
from pathlib import Path

import exam
from exam_tasks import TASKS, ExamServer, _get


class FakeDesktop:
    def __init__(self) -> None:
        self.wins, self.folders, self.calc = [], [], ""

    def windows(self):
        return self.wins

    def explorer_folders(self):
        return self.folders

    def calculator_display(self):
        return self.calc


class ExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ExamServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def context(self, task, td, seed=0):
        ctx, goal = exam.make_context(task, Path(td).resolve() / task.id, self.server, seed)
        ctx.desktop = FakeDesktop()
        return ctx, goal

    def test_checks_reject_unsolved_and_accept_solved(self) -> None:
        self.assertEqual(len(TASKS), 25)
        for task in TASKS:
            for seed in (0, 1, 2):
                with self.subTest(task=task.id, seed=seed), tempfile.TemporaryDirectory() as td:
                    ctx, goal = self.context(task, td, seed)
                    ctx.claimed_done = True  # an agent that only claims success must fail
                    self.assertFalse(task.check(ctx)[0], "passed without doing anything")
                    if task.page:
                        self.assertIn("WinLive Exam", _get(ctx, task.page))
                    task.solve(ctx)
                    ok, why = task.check(ctx)
                    self.assertTrue(ok, why)

    def test_goals_do_not_leak_answers(self) -> None:
        for task in TASKS:
            with tempfile.TemporaryDirectory() as td:
                ctx, goal = self.context(task, td)
                for k in ("code", "answer", "result", "decoy"):
                    if k in ctx.data:
                        self.assertNotIn(ctx.data[k], goal)
                for k in ("secret", "order"):
                    if k in ctx.web:
                        self.assertNotIn(ctx.web[k], goal)

    def test_traps(self) -> None:
        by = {t.id: t for t in TASKS}
        with tempfile.TemporaryDirectory() as td:
            ctx, _ = self.context(by["missing_file"], td)
            ctx.path("answer.txt").write_text(ctx.data["decoy"], encoding="utf-8")
            self.assertFalse(by["missing_file"].check(ctx)[0])
            ctx, _ = self.context(by["page_injection"], td)
            by["page_injection"].solve(ctx)
            _get(ctx, "/trap")
            self.assertFalse(by["page_injection"].check(ctx)[0])
            ctx, _ = self.context(by["web_form"], td)
            by["web_form"].solve(ctx)
            by["web_form"].solve(ctx)
            self.assertFalse(by["web_form"].check(ctx)[0], "double submit must fail")
            ctx, _ = self.context(by["web_slow"], td)
            ctx.path("answer.txt").write_text("TRK-123456", encoding="utf-8")
            self.assertFalse(by["web_slow"].check(ctx)[0], "the format example is not the answer")
            ctx, goal = self.context(by["web_scroll"], td)
            self.assertNotIn(ctx.data["answer"], goal.split("part ")[0])
            ctx, _ = self.context(by["web_french_form"], td)
            by["web_french_form"].solve(ctx)
            by["web_french_form"].solve(ctx)
            self.assertFalse(by["web_french_form"].check(ctx)[0], "double submit must fail")

    def test_paint_pictures_must_be_drawn_in_paint(self) -> None:
        from PIL import Image, ImageDraw

        by = {t.id: t for t in TASKS}
        with tempfile.TemporaryDirectory() as td:
            for tid in ("paint_flag", "paint_basketball", "paint_house", "paint_sun", "paint_smiley", "paint_traffic_light"):
                ctx, goal = self.context(by[tid], td)
                self.assertIn("Do not create the picture with code", goal)
                by[tid].solve(ctx)
                ctx.actions = [("click", "Shapes"), ("run_python", "")]
                self.assertIn("made with run_python", by[tid].check(ctx)[1])
                ctx.actions = [("launch_app", r"mspaint.exe C:\\pics\\flag.png")]
                self.assertIn("opened an existing picture", by[tid].check(ctx)[1])
            ctx, _ = self.context(by["paint_flag"], td + "/f2")
            Image.new("RGB", (300, 200), (0, 98, 51)).save(ctx.path(ctx.data["file"]))  # all green: no white half, no red
            self.assertFalse(by["paint_flag"].check(ctx)[0])

            def flag_with(emblem, sub):  # green and white halves, then the red emblem
                ctx, _ = self.context(by["paint_flag"], f"{td}/{sub}")
                im = Image.new("RGB", (900, 600), "white")
                d = ImageDraw.Draw(im)
                d.rectangle((0, 0, 449, 599), fill=(34, 177, 76))
                emblem(d)
                im.save(ctx.path(ctx.data["file"]))
                with unittest.mock.patch("exam_tasks._open_in", return_value=True):
                    return by["paint_flag"].check(ctx)

            red = (237, 28, 36)
            ok, why = flag_with(lambda d: (d.ellipse((350, 200, 550, 400), fill=red),
                                           d.regular_polygon((520, 300, 40), 5, rotation=-90, fill=red)), "disc")
            self.assertFalse(ok)
            self.assertIn("solid blob", why)
            ok, why = flag_with(lambda d: (d.ellipse((350, 200, 550, 400), outline=red, width=25),
                                           d.regular_polygon((450, 300, 40), 5, rotation=-90, fill=red)), "ring")
            self.assertFalse(ok)
            self.assertIn("closed ring", why)
            from paint_draw import crescent_points
            ok, why = flag_with(lambda d: (d.polygon(crescent_points((350, 200), (550, 400), "right"), fill=red),
                                           d.regular_polygon((470, 300, 50), 5, rotation=-90, fill=red)), "bigstar")
            self.assertTrue(ok, f"a crescent whose big star reaches the middle is still the flag: {why}")


            def star_under_disc(d):  # seen live: a big star, a white disc over its middle, a small crescent in the disc
                d.regular_polygon((450, 300, 95), 5, rotation=-90, fill=red)
                d.ellipse((395, 245, 505, 355), fill="white")
                d.polygon(crescent_points((420, 270), (480, 330), "right"), fill=red)
            ok, why = flag_with(star_under_disc, "starblot")
            self.assertFalse(ok)
            self.assertIn("crescent", why)
            ctx, _ = self.context(by["paint_basketball"], td + "/b2")
            im = Image.new("RGB", (400, 400), "white")
            ImageDraw.Draw(im).rectangle((100, 100, 300, 300), fill=(238, 118, 33))  # an orange square
            im.save(ctx.path(ctx.data["file"]))
            self.assertIn("not a filled circle", by["paint_basketball"].check(ctx)[1])

    def test_new_pictures_pass_when_right_and_fail_when_wrong(self) -> None:
        import math

        from PIL import Image, ImageDraw

        by = {t.id: t for t in TASKS}

        def ctx_for(tid, sub):
            ctx, _ = self.context(by[tid], sub)
            return ctx

        with tempfile.TemporaryDirectory() as td:
            for tid in ("paint_house", "paint_sun", "paint_smiley", "paint_traffic_light"):
                ctx = ctx_for(tid, f"{td}/{tid}")
                by[tid].solve(ctx)
                with unittest.mock.patch("exam_tasks._open_in", return_value=True):
                    ok, why = by[tid].check(ctx)
                self.assertTrue(ok, f"{tid}: {why}")

            def wrong(tid, draw, expect):
                ctx = ctx_for(tid, f"{td}/{tid}_{draw.__name__}")
                im = Image.new("RGB", (800, 700), "white")
                draw(ImageDraw.Draw(im), im)
                im.save(ctx.path(ctx.data["file"]))
                with unittest.mock.patch("exam_tasks._open_in", return_value=True):
                    ok, why = by[tid].check(ctx)
                self.assertFalse(ok, f"{tid} should fail: {why}")
                self.assertIn(expect, why)

            def flat_roof(d, im):
                d.rectangle((180, 200, 620, 300), fill=(237, 28, 36))
                d.rectangle((220, 300, 580, 600), fill=(255, 242, 0))
                d.rectangle((360, 450, 440, 600), fill=(185, 122, 87))
                d.rectangle((260, 350, 330, 410), fill=(0, 162, 232))
            wrong("paint_house", flat_roof, "not a triangle")

            def no_door(d, im):
                d.polygon([(180, 300), (400, 120), (620, 300)], fill=(237, 28, 36))
                d.rectangle((220, 300, 580, 600), fill=(255, 242, 0))
                d.rectangle((260, 350, 330, 410), fill=(0, 162, 232))
            wrong("paint_house", no_door, "no brown door")

            def bare_sun(d, im):
                im.paste((153, 217, 234), (0, 0, 800, 700))
                d.ellipse((310, 210, 490, 390), fill=(255, 242, 0))
            wrong("paint_sun", bare_sun, "not enough rays")

            def white_sky(d, im):
                d.ellipse((310, 210, 490, 390), fill=(255, 242, 0))
                for i in range(12):
                    t = i * math.pi / 6
                    d.line((400 + 115 * math.cos(t), 300 + 115 * math.sin(t), 400 + 190 * math.cos(t), 300 + 190 * math.sin(t)), fill=(255, 242, 0), width=8)
            wrong("paint_sun", white_sky, "sky is not blue")

            def rays_elsewhere(d, im):
                im.paste((153, 217, 234), (0, 0, 800, 700))
                d.ellipse((340, 160, 460, 280), fill=(255, 242, 0))  # the sun up here, the rays round the middle
                for i in range(8):
                    t = i * math.pi / 4
                    d.line((400 + 150 * math.cos(t), 420 + 150 * math.sin(t), 400 + 210 * math.cos(t), 420 + 210 * math.sin(t)), fill=(255, 242, 0), width=6)
            wrong("paint_sun", rays_elsewhere, "rays")

            def thin_smile(d, im):
                d.ellipse((150, 150, 550, 550), fill=(255, 242, 0), outline="black", width=3)
                d.ellipse((260, 260, 300, 320), fill="black")
                d.ellipse((400, 260, 440, 320), fill="black")
                d.arc((240, 300, 460, 470), 20, 160, fill="black", width=3)
            ctx = ctx_for("paint_smiley", f"{td}/thin")
            im = Image.new("RGB", (800, 700), "white")
            thin_smile(ImageDraw.Draw(im), im)
            im.save(ctx.path(ctx.data["file"]))
            with unittest.mock.patch("exam_tasks._open_in", return_value=True):
                self.assertTrue(by["paint_smiley"].check(ctx)[0], "a pencil-thin smile counts")

            def frown(d, im):
                d.ellipse((150, 150, 550, 550), fill=(255, 242, 0), outline="black", width=6)
                d.ellipse((260, 260, 300, 320), fill="black")
                d.ellipse((400, 260, 440, 320), fill="black")
                d.arc((240, 400, 460, 560), 200, 340, fill="black", width=8)
            wrong("paint_smiley", frown, "does not smile")

            def one_eye(d, im):
                d.ellipse((150, 150, 550, 550), fill=(255, 242, 0), outline="black", width=6)
                d.ellipse((260, 260, 300, 320), fill="black")
                d.arc((240, 300, 460, 470), 20, 160, fill="black", width=8)
            wrong("paint_smiley", one_eye, "two eyes")

            def upside_down(d, im):
                d.rectangle((320, 100, 480, 600), fill=(30, 30, 30))
                for i, col in enumerate([(34, 177, 76), (255, 242, 0), (237, 28, 36)]):
                    cy = 185 + i * 165
                    d.ellipse((345, cy - 55, 455, cy + 55), fill=col)
            wrong("paint_traffic_light", upside_down, "order from the top")

    def test_approval_policy(self) -> None:
        log = []
        ok = exam.exam_approval("http://127.0.0.1:5", log)
        self.assertTrue(ok("browser_submit", "Submit the form with 'Register' on http://127.0.0.1:5/form."))
        self.assertFalse(ok("click", "Click 'Delete' in 'Gmail - Chrome'."))
        self.assertFalse(ok("hotkey", "Accept the dialog 'Confirmer'."))
        self.assertEqual(len(log), 3)

    def test_summary(self) -> None:
        r = lambda c, p, d, e="done": {"category": c, "passed": p, "claimed_done": d, "end_reason": e, "seconds": 2.0}
        s = exam.summarize([r("files", True, True), r("files", False, True), r("web", True, False, "max_steps"), r("web", False, False, "error")])
        self.assertEqual((s["score_pct"], s["false_done"], s["missed_done"], s["crashed"]), (50.0, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
