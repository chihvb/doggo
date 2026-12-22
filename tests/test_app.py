"""The app around the agent: folders, keys, settings, starting and stopping, the window. No real key, no network."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent_process  # noqa: E402
import app_link  # noqa: E402
import app_paths  # noqa: E402
import app_settings  # noqa: E402
import key_store  # noqa: E402
from gemini_keys import keys_from_env  # noqa: E402

KEYS = [f"AIzaTESTtestTESTtest{i:019d}" for i in range(12)]
FAKE_AGENT = '''
import sys, json
def tell(event, **data): print("\\x1edoggo " + json.dumps({"event": event, **data}), flush=True)
print("Connecting to the model", flush=True)
tell("ready", voice=False); tell("state", state="idle", text="")
for line in sys.stdin:
    line = line.strip()
    if line == "quit": print("bye", flush=True); break
    if line == "crash": sys.exit(3)
    if line == "hang":
        import time; time.sleep(60)
    if line == "delete": tell("ask", text="Shell: del", detail="del a.txt"); continue
    if line in ("yes", "no"): tell("said", text="You said " + line); tell("state", state="listening", text=""); continue
    tell("heard", text=line); tell("said", text="I "); tell("said", text="I heard " + line)
'''


class Folders(unittest.TestCase):
    def test_from_source_everything_stays_in_the_project(self):
        with patch.dict(os.environ, {"DOGGO_DATA_DIR": ""}):
            self.assertEqual(app_paths.data_dir(), Path(app_paths.__file__).resolve().parent)
        self.assertEqual(app_paths.script_command("a.py"), [sys.executable, "-B", "a.py"])

    def test_installed_it_keeps_its_things_with_the_user_and_runs_scripts_itself(self):
        with patch.object(sys, "frozen", True, create=True), patch.dict(os.environ, {"DOGGO_DATA_DIR": "", "LOCALAPPDATA": r"C:\U\Local"}):
            self.assertEqual(app_paths.data_dir(), Path(r"C:\U\Local\Doggo"))
            self.assertEqual(app_paths.script_command("a.py"), [sys.executable, "--run-script", "a.py"])
            self.assertEqual(agent_process.agent_command(["--ptt"]), [sys.executable, "--run-agent", "--ptt"])


    def test_old_logs_go_but_only_in_the_installed_app(self):
        with tempfile.TemporaryDirectory() as name:
            folder, old = Path(name), time.time() - 20 * 86400
            files = [folder / p for p in ("logs/trajectories/a/1.png", "logs/trajectories/a/2.png", "logs/model_quota.json", "memory/1.db", "keys.dat")]
            for f in files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("x")
                os.utime(f, (old, old))
            new = folder / "logs/trajectories/b/3.png"
            new.parent.mkdir()
            new.write_text("x")
            self.assertEqual(app_paths.tidy_logs(folder), 0, "from source nothing is deleted")
            with patch.object(sys, "frozen", True, create=True):
                self.assertEqual(app_paths.tidy_logs(folder), 2)
            self.assertEqual([f.exists() for f in files], [False, False, True, True, True])
            self.assertTrue(new.exists())
            self.assertFalse((folder / "logs/trajectories/a").exists())


    def test_a_failing_script_only_says_why(self):
        import subprocess

        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "s.py"
            for code, want, words in (("print('ça', __name__)", 0, "ça __main__"), ("1/0", 1, "ZeroDivisionError"), ("import sys; sys.exit(4)", 4, "")):
                script.write_text(code, encoding="utf-8")
                done = subprocess.run([sys.executable, str(Path(app_paths.__file__).with_name("launcher_gui.py")), "--run-script", str(script)],
                                      capture_output=True, text=True, encoding="utf-8")
                self.assertEqual(done.returncode, want)
                self.assertIn(words, done.stdout + done.stderr)


class Keys(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "keys.dat"

    def test_saved_keys_come_back_and_are_not_readable_in_the_file(self):
        self.assertEqual(key_store.save_keys([KEYS[0], f' GEMINI_API_KEY="{KEYS[1]}"\n', KEYS[0]], self.path), KEYS[:2])
        self.assertEqual(key_store.load_keys(self.path), KEYS[:2])
        self.assertNotIn(KEYS[0][:12], self.path.read_text())

    def test_at_most_ten_and_a_damaged_file_is_no_key(self):
        self.assertEqual(len(key_store.save_keys(KEYS, self.path)), 10)
        for junk in ("", "[]", '{"keys": ["aGVsbG8=", 5]}'):
            self.path.write_text(junk)
            self.assertEqual(key_store.load_keys(self.path), [])

    def test_env_keys_come_first_and_the_example_text_is_no_key(self):
        env = {k: "" for k in os.environ if k.startswith("GEMINI_API_KEY")}
        with patch.dict(os.environ, {**env, "GEMINI_API_KEY": KEYS[0], "GEMINI_API_KEY_2": "your_google_ai_studio_api_key_here"}):
            self.assertEqual(keys_from_env(saved=[KEYS[1], KEYS[0]]), KEYS[:2])

    def test_the_check_says_what_is_wrong(self):
        for code, status, usable in ((200, "ok", True), (400, "wrong", False), (403, "blocked", False), (429, "busy", True), (404, "no_model", False), (503, "offline", False)):
            answer = key_store.check_key(KEYS[0], ask=lambda *_a, c=code: c)
            self.assertEqual((answer.status, answer.usable), (status, usable))
            self.assertNotIn(KEYS[0], answer.message)

        def no_network(*_a):
            raise OSError("getaddrinfo failed")

        self.assertEqual(key_store.check_key(KEYS[0], ask=no_network).status, "offline")
        self.assertEqual(key_store.check_key("not a key", ask=no_network).status, "wrong")

    def test_the_key_goes_in_a_header_not_in_the_address(self):
        class Answer:
            status = 200
            __enter__ = lambda s: s  # noqa: E731
            __exit__ = lambda s, *a: None  # noqa: E731

        with patch("key_store.urllib.request.urlopen", return_value=Answer()) as opened:
            key_store._ask_google(KEYS[0], "m", 1.0)
        request = opened.call_args[0][0]
        self.assertNotIn(KEYS[0], request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), KEYS[0])


class Settings(unittest.TestCase):
    def test_old_launcher_settings_still_count(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, app_settings.SETTINGS_FILE).write_text(json.dumps({"mode": "ptt", "mouse_speed": "fast", "exclude_apps": "A"}))
            data = app_settings.load_settings(Path(folder))
            self.assertEqual((data["mode"], data["talk"], data["mouse_speed"]), ("drive", "hold", "fast"))
            args = app_settings.build_agent_args(data)
            self.assertIn("--ptt", args)
            self.assertEqual(args[args.index("--exclude-app") + 1], "A")
            Path(folder, app_settings.SETTINGS_FILE).write_text("{broken")
            self.assertEqual(app_settings.load_settings(Path(folder)), app_settings.DEFAULT_SETTINGS)

    def test_what_each_choice_means(self):
        base = app_settings.DEFAULT_SETTINGS
        self.assertNotIn("--no-audio", app_settings.build_agent_args(base))
        self.assertIn("--no-audio", app_settings.build_agent_args({**base, "talk": "type"}))
        self.assertIn("--dry-run", app_settings.build_agent_args({**base, "mode": "dry_run"}))
        self.assertIn("guide", app_settings.build_agent_args({**base, "mode": "guide"}))
        self.assertEqual(app_settings.agent_env(base), {}, "the defaults leave .env its say")
        self.assertEqual(app_settings.agent_env({**base, "predict_next": False, "microphone": "M"}), {"PREDICT_NEXT": "false", "MICROPHONE": "M"})

    def test_the_agent_understands_every_option(self):
        import main

        for change in ({}, {"talk": "hold", "speaker": True, "private_app": "Excel"}, {"talk": "type", "mode": "background"}, {"mode": "guide", "mouse_speed": "slow"}):
            with patch.object(sys, "argv", ["main.py", *app_settings.build_agent_args({**app_settings.DEFAULT_SETTINGS, **change})]):
                main._parse_args()


class Reports(unittest.TestCase):
    def test_events_travel_as_lines_and_only_to_a_window(self):
        import io

        with patch.dict(os.environ, {"DOGGO_WINDOW": "1"}), patch("sys.stdout", io.StringIO()) as out:
            app_link.tell("said", text="ça va\nbien")
            self.assertEqual(app_link.read(out.getvalue()), {"event": "said", "text": "ça va\nbien"})
            self.assertEqual(out.getvalue().count("\n"), 1)
        with patch.dict(os.environ, {"DOGGO_WINDOW": ""}), patch("sys.stdout", io.StringIO()) as out:
            app_link.tell("said", text="x")
            self.assertEqual(out.getvalue(), "")
        self.assertIsNone(app_link.read("INFO an ordinary line"))
        self.assertIsNone(app_link.read(app_link.MARK + "{cut"))

    def test_why_the_connection_failed(self):
        from live_agent import connection_problem

        for error, kind in (("received 1011 RESOURCE_EXHAUSTED quota", "quota"), ("1007 API key not valid. Please pass a valid API key.", "key"),
                            ("[Errno 11001] getaddrinfo failed", "offline"), ("1008 policy violation", "refused"), ("1006 closed", "lost")):
            self.assertEqual(connection_problem(error)[0], kind)

    def test_a_question_comes_with_the_whole_command(self):
        from live_agent import LiveComputerUseAgent

        agent = LiveComputerUseAgent.__new__(LiveComputerUseAgent)
        agent.overlay, agent.pending_programmatic = None, {"kind": "shell", "command": "del " + "a" * 100}
        with patch("live_agent.app_link.tell") as tell:
            agent._ui_state("confirm", "Shell: del aaa")
        self.assertEqual((tell.call_args[0][0], tell.call_args[1]["detail"]), ("ask", "del " + "a" * 100))


class BrowserBridge(unittest.TestCase):
    def test_a_web_page_cannot_pose_as_the_extension(self):
        import socket

        from browser_dom import _LocalExtensionBridgeServer

        server = _LocalExtensionBridgeServer(port=0)
        server.start()
        self.addCleanup(server.stop)

        def knock(origin):
            with socket.create_connection(("127.0.0.1", server.port), timeout=3) as s:
                s.sendall(f"GET / HTTP/1.1\r\nHost: x\r\nSec-WebSocket-Key: abc=\r\nOrigin: {origin}\r\n\r\n".encode())
                answer = s.recv(200).split(b"\r\n")[0]
                return answer, server.connected

        for site in ("https://evil.example", "http://localhost:3000", "null", "https://chrome-extension.example"):
            answer, inside = knock(site)
            self.assertIn(b"403", answer)
            self.assertFalse(inside, site)
        self.assertIn(b"101", knock("chrome-extension://abcdefghijklmnop")[0])


def fake_command(_args):
    return [sys.executable, "-c", FAKE_AGENT]


class Process(unittest.TestCase):
    def drain(self, agent, until, seconds=10):
        got, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                got.append(agent.news.get(timeout=0.1))
            except Exception:  # noqa: BLE001 - queue.Empty
                continue
            if until(got[-1]):
                return got
        self.fail(f"nothing came: {got}")

    def test_talk_stop_and_a_dog_that_hangs(self):
        agent = agent_process.AgentProcess(fake_command)
        agent.start([])
        self.drain(agent, lambda n: n[0] == "event" and n[1]["event"] == "ready")
        self.assertTrue(agent.say("two\nlines"), "a request is always one line")
        news = self.drain(agent, lambda n: n[0] == "event" and n[1].get("text") == "I heard two lines")
        self.assertIn(("event", {"event": "heard", "text": "two lines"}), news)
        agent.stop()
        self.assertFalse(agent.running)
        self.assertEqual(self.drain(agent, lambda n: n[0] == "ended")[-1], ("ended", 0))
        self.assertFalse(agent.say("anyone?"))
        self.assertIn("bye\n", agent.log)
        agent.start([])
        agent.say("hang")
        start = time.monotonic()
        with patch("agent_process.release_held_input") as let_go:
            agent.stop(patience=0.3)
        self.assertFalse(agent.running)
        self.assertLess(time.monotonic() - start, 5)
        let_go.assert_called_once()


@unittest.skipUnless(sys.platform == "win32", "the window is for Windows")
class Window(unittest.TestCase):
    """The real window, never shown, with a stand-in for the agent."""

    def setUp(self):
        try:
            import doggo_window
        except ImportError as exc:
            self.skipTest(str(exc))
        self.w = doggo_window
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        clean = {k: "" for k in os.environ if k.startswith(("GEMINI_API_KEY", "OPENROUTER", "NVIDIA"))}
        for p in (patch.dict(os.environ, {**clean, "GEMINI_API_KEY": "", "DOGGO_DATA_DIR": self.folder.name}), patch("config.load_dotenv"),
                  patch("key_store._ask_google", return_value=200)):
            p.start()
            self.addCleanup(p.stop)
        self.app = None

    def open(self):
        self.app = self.w.DoggoApp(agent=agent_process.AgentProcess(fake_command))
        self.app.root.withdraw()
        self.addCleanup(self.app.close)
        self.spin(lambda: True)
        return self.app

    def spin(self, until, seconds=10, what=""):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.root.update()
            if until():
                return
            time.sleep(0.02)
        self.fail(what or f"waited too long; log: {''.join(self.app.agent.log)[-800:]}")

    def test_a_new_person_is_welcomed_enters_a_key_and_wakes_him(self):
        app = self.open()
        page = app.page
        self.assertEqual(type(page).__name__, "Welcome")
        page.next.invoke()
        self.assertEqual(page.next.cget("state"), "disabled", "no key, no next page")
        from doggo_welcome import KeyField

        key_field = next(c for c in page.body.winfo_children() if isinstance(c, KeyField))
        with patch("key_store._ask_google", return_value=400):
            key_field.entry.insert(0, KEYS[0])
            key_field.check()
            self.spin(lambda: "know this key" in key_field.result.cget("text"))
        self.assertEqual(app.key_count(), 0, "a wrong key is not kept")
        key_field.check()
        self.spin(lambda: key_field.result.cget("text") == "Your key works.")
        self.assertEqual((app.key_count(), key_field.entry.get(), page.next.cget("state")), (1, "", "normal"))
        for _ in range(4):
            page.next.invoke()
        self.assertTrue(app.settings["welcomed"])
        self.spin(lambda: app.ready)
        self.assertEqual(app.state, "idle")
        app.close()
        again = self.w.DoggoApp(agent=agent_process.AgentProcess(fake_command))
        again.root.withdraw()
        self.assertTrue(again._at_home(), "the welcome comes only once")
        again.close()

    def ready_app(self):
        key_store.save_keys([KEYS[0]])
        app = self.open()
        app.change("step_aside", False)
        return app

    def test_typed_while_asleep_wakes_him_and_reaches_him_once(self):
        app = self.ready_app()
        app.tell("open  Notepad")
        self.spin(lambda: app._bubbles[-1]["words"] == "I heard open Notepad")
        self.assertEqual([(b["who"], b["words"]) for b in app._bubbles], [("you", "open Notepad"), ("doggo", "I heard open Notepad")])

    def test_his_question_shows_the_command_and_takes_the_answer(self):
        app = self.ready_app()
        app.tell("delete")
        self.spin(lambda: app._ask_card is not None)
        self.assertEqual(app.state, "ask")
        # Moving the mouse towards the question makes him report "paused"; that and his next words used to remove it.
        for event in ({"event": "state", "state": "listening", "text": "Paused while you use the PC"}, {"event": "said", "text": "May I?"}, {"event": "paused", "on": True}):
            app._hear(event)
            self.assertTrue(app._ask_card is not None and app._ask_card.winfo_exists() and app.state == "ask", event)
        app.show_settings()
        app.show_home()
        self.assertTrue(app._ask_card.winfo_exists())
        self.assertTrue(app.root.attributes("-topmost"))
        app.answer(False)
        self.spin(lambda: app._bubbles[-1]["words"] == "You said no")
        self.assertIsNone(app._ask_card)
        self.assertFalse(app.root.attributes("-topmost"))
        app._hear({"event": "ask", "text": "Click: Buy"})
        app._hear({"event": "answered"})
        self.assertIsNone(app._ask_card, "answered by voice or above the dog")

    def test_he_cannot_approve_himself(self):
        app = self.ready_app()
        app.tell("delete")
        self.spin(lambda: app._ask_card is not None)
        with patch("doggo_window._he_did_it", return_value=True):
            app.answer(True)
            app.entry.insert(0, "yes")
            app._send()
        self.assertIsNotNone(app._ask_card, "his own click is not an answer")
        self.assertNotIn("You said yes", [b["words"] for b in app._bubbles])
        import ctypes

        from win_input import INPUT_TAG

        ctypes.windll.user32.SetMessageExtraInfo(INPUT_TAG)
        self.assertTrue(self.w._he_did_it())
        ctypes.windll.user32.SetMessageExtraInfo(0)
        self.assertFalse(self.w._he_did_it())
        from win_bridge import _AGENT_OVERLAY_WINDOW_TITLES

        self.assertIn(app.root.title(), _AGENT_OVERLAY_WINDOW_TITLES)

    def test_a_crash_is_said_and_sleep_is_not_a_crash(self):
        app = self.ready_app()
        app.tell("crash")
        self.spin(lambda: "stopped by himself" in app._notice[0])
        self.assertEqual(app.state, "asleep")
        app.wake()
        self.spin(lambda: app.ready)
        self.assertEqual(app._notice[0], "", "a new start clears the old message")
        app.sleep()
        self.spin(lambda: app.state == "asleep" and not app.stopping)
        self.assertEqual(app._notice[0], "")

    def test_no_key_no_start(self):
        app = self.open()
        app.show_home()
        app.wake()
        self.assertFalse(app.agent.running)
        self.assertIn("needs a Gemini key", app._notice[0])

    def test_every_page_opens_and_changes_are_kept(self):
        app = self.ready_app()
        for page in (app.show_settings, app.show_help, app.show_log, app.show_home, app.show_settings):
            page()
            app.root.update()
        app.change("mouse_speed", "slow")
        self.assertEqual(app_settings.load_settings()["mouse_speed"], "slow")
        app._remove_key(KEYS[0])
        self.assertEqual(app.key_count(), 0)
        self.assertEqual("".join(app.agent.log), "", "no error behind the scenes")


if __name__ == "__main__":
    unittest.main()
