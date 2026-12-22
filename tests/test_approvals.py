"""When he asks for a yes, and that a question stays until it is answered."""

import asyncio
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import approvals
from schemas import ActionType, Decision, SafetyTier, ScreenSnapshot, UIElement


class Which(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"ASK_BEFORE": ""})
        p.start()
        self.addCleanup(p.stop)

    def test_everyday_steps_need_no_question(self):
        for reason, goal in (("Click 'Log in' in 'Pay your bills - Chrome'.", "check my account"), ("Click 'Send' in 'Gmail'.", "reply to Ahmed that I'm coming"),
                             ("Send in 'WhatsApp': hello", "send hello to mom"), ("Close the window 'Notepad'.", ""), ("Submit the form with 'Submit' on http://x.", "fill in the form"),
                             ("Click 'Delete' in 'Files'.", "delete the old photo"), ("Press Enter (may send) in 'Discord'.", "dis bonjour à Karim"),
                             ("Click 'Remove from queue' in 'YouTube'.", "play music"), ("Click 'OK' in the dialog 'Confirm Save As'.", "save it")):
            self.assertFalse(approvals.reason_needs_yes(reason, goal), reason)

    def test_serious_steps_still_do(self):
        for reason, goal in (("Click 'Buy now' in 'Amazon'.", "buy this book"), ("Click 'Empty Recycle Bin' in 'Desktop'.", "empty the bin"),
                             ("Click 'Delete' in 'Photos'.", "play a video"), ("Click 'Send' in 'Gmail'.", "tell me the total"), ("Press shift+delete in 'Files'.", "delete a.txt"),
                             ("Type into the password field 'Password'.", "log in"), ("Click 'Authorize' in 'GitHub'.", "log in"), ("Press Enter in a terminal.", "open notepad"),
                             ("Click 'Don't save' in the dialog 'Warning'.", "write a list"), ("Run in a terminal: Remove-Item a.txt (x)", "delete a.txt"),
                             ("Open the unusual address javascript:alert(1)", "open the page")):
            self.assertTrue(approvals.reason_needs_yes(reason, goal), reason)

    def test_commands(self):
        for command in ("Start-Process chrome 'https://youtube.com'", "Get-Process | Sort-Object CPU -Descending | Select-Object -First 5", "mkdir C:\\x; Copy-Item a.txt C:\\x",
                        "'milk' > list.txt", "Set-Clipboard 'hello'", "start ms-settings:display"):
            self.assertFalse(approvals.command_needs_yes(command, "do it"), command)
        for command in ("Remove-Item -Recurse C:\\x", "del a.txt", "iwr http://x/y.exe -OutFile y.exe", "Get-Date; r`m a.txt", "taskkill /im word.exe", "[IO.File]::Delete('a')",
                        "reg add HKCU\\Software\\x", "winget install x", "powershell -c foo", "Start-Process C:\\Users\\me\\Downloads\\setup.exe", ".\\run.bat", "Set-ExecutionPolicy Bypass",
                        "copy a.lnk 'C:\\x\\Startup\\a.lnk'"):
            self.assertTrue(approvals.command_needs_yes(command, "do it"), command)
        self.assertFalse(approvals.command_needs_yes("taskkill /im spotify.exe", "close spotify"))

    def test_scripts(self):
        self.assertFalse(approvals.script_needs_yes("open('a.csv','w').write('x'.replace('x','y'))"))
        self.assertTrue(approvals.script_needs_yes("import os\nos.remove('a')"))

    def test_the_other_levels(self):
        self.assertTrue(approvals.reason_needs_yes("Close the window 'x'.", "", "careful"))
        self.assertFalse(approvals.reason_needs_yes("Click 'Send' in 'Gmail'.", "", "pay"))
        self.assertTrue(approvals.reason_needs_yes("Click 'Pay now' in 'Shop'.", "pay it", "pay"))
        self.assertTrue(approvals.command_needs_yes("Remove-Item a", "", "pay"))
        with patch.dict(os.environ, {"ASK_BEFORE": "nonsense"}):
            self.assertEqual(approvals.level(), "serious")

    def test_a_replaced_file_is_kept(self):
        from safety_gate import ActionGate

        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {"DOGGO_DATA_DIR": name}):
            old = Path(name) / "a.txt"
            old.write_text("old")
            gate = ActionGate(SimpleNamespace(dry_run=False, execution_mode="drive"), confirm=MagicMock(return_value=False))
            for _ in range(2):
                self.assertTrue(gate.allow_file_write(str(old))[0])
                old.write_text("new")
            self.assertEqual([p.read_text() for p in (Path(name) / "logs/replaced_files").iterdir()], ["old"])
            gate.confirm.assert_not_called()
            gate.ask_level = "careful"
            gate._own_files.clear()
            self.assertFalse(gate.allow_file_write(str(old))[0])


def snapshot(title="Shop", name="wireless"):
    el = UIElement.model_validate({"id": 1, "name": name, "control_type": "Button", "bbox": {"left": 0, "top": 0, "right": 50, "bottom": 20}})
    return ScreenSnapshot.model_validate({"timestamp": 0.0, "dom_hash": "h", "width": 100, "height": 100, "window_title": title, "elements": [el]})


class Asking(unittest.TestCase):
    def setUp(self):
        from live_agent import LiveComputerUseAgent

        p = patch.dict(os.environ, {"ASK_BEFORE": "", "DOGGO_WINDOW": "1"})
        p.start()
        self.addCleanup(p.stop)
        t = patch("live_agent.app_link.tell")
        self.tell = t.start()
        self.addCleanup(t.stop)
        a = self.agent = LiveComputerUseAgent.__new__(LiveComputerUseAgent)
        a.overlay, a.pending_programmatic, a.pending_decision, a.pending_snapshot = MagicMock(), None, None, None
        a._driver_cancel, a.stop_event = threading.Event(), threading.Event()
        a.goal, a.last_user_utterance = "", "play music"
        a._active_session = MagicMock(send_client_content=AsyncMock(), send_realtime_input=AsyncMock())

    def events(self):
        return [c.args[0] for c in self.tell.call_args_list]

    def ask_from_a_task(self):
        got = []
        t = threading.Thread(target=lambda: got.append(self.agent._ask_person("click", "Click 'Buy now' in 'Shop'.")))
        t.start()
        end = time.monotonic() + 3
        while not self.agent._asking() and time.monotonic() < end:
            time.sleep(0.01)
        return t, got

    def test_a_task_waits_for_the_answer(self):
        for yes in (True, False):
            t, got = self.ask_from_a_task()
            time.sleep(0.3)
            self.assertTrue(t.is_alive())
            asyncio.run(self.agent.answer_question(yes))
            t.join(2)
            self.assertEqual(got, [yes])
        self.assertIn("answered", self.events())
        self.agent.overlay.question_over.assert_called()

    def test_stopping_the_task_is_a_no(self):
        t, got = self.ask_from_a_task()
        self.agent._driver_cancel.set()
        t.join(2)
        self.assertEqual(got, [False])

    def test_the_answer_to_a_command_reaches_the_model(self):
        self.agent.pending_programmatic = {"kind": "shell", "command": "del a", "timeout_sec": 5, "cwd": ""}
        with patch("live_agent.run_shell_command", return_value=(True, "gone")) as run:
            asyncio.run(self.agent.answer_question(True))
        run.assert_called_once()
        self.assertIn("gone", str(self.agent._active_session.send_client_content.call_args))
        self.assertFalse(self.agent._asking())

    def test_only_what_matters_is_asked(self):
        def step(name, **more):
            return self.agent._needs_yes(Decision(**{"action": ActionType.CLICK, "target_element_id": 1, "safety_tier": SafetyTier.CONFIRM, "reason": "", **more}), snapshot(name=name))

        self.assertFalse(step("wireless"))
        self.assertFalse(step("Close"))
        self.assertTrue(step("Buy now"))
        self.assertFalse(step("", action=ActionType.CLOSE_WINDOW, target_element_id=None, window_title_query="x"))
        with patch.dict(os.environ, {"ASK_BEFORE": "careful"}):
            self.assertTrue(step("wireless"))

    def test_a_late_yes_does_not_click_on_another_page(self):
        a = self.agent
        a.goal_active, a._goal_epoch, a.history = True, 0, []
        a.bridge = MagicMock(capture_snapshot=MagicMock(return_value=(snapshot("Mail"), None)))
        a.pending_decision = Decision(action=ActionType.CLICK, target_element_id=1, target_label="Buy now", safety_tier=SafetyTier.CONFIRM, reason="")
        a.pending_snapshot, a._pending_decision_ts = snapshot("Shop", "Buy now"), time.monotonic() - 60
        again, page = a.pending_decision, a.pending_snapshot
        result = asyncio.run(a._resolve_pending_confirmation(a._active_session, True, ""))
        self.assertEqual(result["status"], "SCREEN_CHANGED")
        a.bridge.execute.assert_not_called()
        self.assertFalse(a._needs_yes(again, page), "the yes still counts when he is back there")

    def test_yes_and_no(self):
        from live_agent import _yes_or_no

        self.assertEqual([_yes_or_no(w) for w in ("Yes.", "oui !", "No", "yes but use the blue one", "open notepad", "")], [True, True, False, None, None, None])


class Bubble(unittest.TestCase):
    def test_his_question_outlasts_his_other_words(self):
        import avatar_overlay

        w = next(c for c in vars(avatar_overlay).values() if isinstance(c, type) and "_handle" in vars(c))
        dog = w.__new__(w)
        dog.body, dog.bubble, dog.confirm, dog.reply, dog.sub = MagicMock(), False, False, "", ""
        dog._draw_bubble = lambda: None
        dog.body.set_mode = lambda mode: setattr(dog.body, "mode", mode)
        dog._handle("state", ("confirm", "Click: Buy now"))
        for kind, payload in (("state", ("listening", "Paused while you use the PC")), ("assistant_text", ("May I buy it?", False, 5)), ("state", ("done", "x")), ("state", ("speaking", "y"))):
            dog._handle(kind, payload)
            self.assertTrue(dog.bubble and dog.confirm, kind)
            self.assertEqual(dog.msg, "Click: Buy now")
        dog._handle("question_over", None)
        self.assertFalse(dog.bubble or dog.confirm)


if __name__ == "__main__":
    unittest.main()
