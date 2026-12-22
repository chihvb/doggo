"""The dog on the screen: what he understands, what he does, what he knows about himself. No window is opened, no model is asked."""

import asyncio
import json
import math
import random
import sys
import time
import types as T
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dog_commands
import win_input
from config import AppConfig
from dog_body import ACTIONS, PLACES, QUIET, SIZES, STATE_TO_SPRITE, TRICKS, DogBody, Geometry, Win, find_window
from dog_commands import parse, topic_asked
from live_agent import _OWN_TOOLS, SYSTEM_INSTRUCTION, LiveComputerUseAgent, _build_tools

SPRITES = {"idle", "sit", "laydown", "sleep", "silly", "done", "listening", "thinking", "acting", "speaking"} | {
    f"{n}_{d}" for n in ("walk_1", "walk_2", "run_1", "run_2", "throw", "catch") for d in "lr"}


class Room:
    """A pretend screen with a pointer and windows."""

    def __init__(self, **kw):
        self.pointer = (1500, 500)
        self.wins = [Win(8, "YouTube - Google Chrome", "chrome", 0, 0, 1920, 1040, False, (500, 900)),
                     Win(7, "Doc - Notepad", "notepad", 400, 400, 1100, 900, False, (500, 700, 900)),
                     Win(9, "Report - Word", "winword", 100, 300, 900, 800, True), Win(10, "Calc", "calc", 500, 450, 900, 900, False, ())]
        self.t = 100.0
        self.dog = DogBody(Geometry(1920, 1080), SPRITES, windows=lambda: self.wins, edge=self.edge, cursor=lambda: self.pointer, rng=random.Random(5), **kw)
        self.run(0.04)

    def edge(self, hwnd):
        return next(((w.left, w.top, w.right) for w in self.wins if w.hwnd == hwnd and not w.minimized), None)

    def run(self, seconds, **kw):
        seen = []
        for _ in range(max(1, round(seconds / 0.04))):
            self.t += 0.04
            self.dog.tick(self.t, **kw)
            if not seen or seen[-1] != self.dog.action:
                seen.append(self.dog.action)
        return seen

    def at(self, place):
        return math.dist((self.dog.x, self.dog.y), self.dog.geo.spot(place)) < 1


class WordsTest(unittest.TestCase):
    def check(self, rows, **kw):
        for text, want in rows.items():
            with self.subTest(text=text):
                self.assertEqual([tuple(x for x in c if x) for c in parse(text, **kw)], want)

    def test_moves_and_tricks(self):
        self.check({
            "go to the top left": [("go", "top left")], "Can you go to the bottom right corner please?": [("go", "bottom right")],
            "doggo, move to the left": [("go", "left")], "jump to the top right": [("go", "top right")], "go to the other side": [("go", "other side")],
            "go to the top of the screen": [("go", "top")], "sit in the bottom left corner": [("go", "bottom left"), ("sit",)],
            "sit on Chrome": [("sit", "chrome")], "go sit on the Notepad window": [("sit", "notepad")], "sit on this window": [("sit", "window")],
            "come here": [("come",)], "follow my mouse": [("follow",)], "stop following me": [("stay",)], "don't move": [("stay",)],
            "you're in my way": [("aside",)], "get bigger": [("bigger",)], "you're too big": [("smaller",)], "take a nap": [("sleep",)],
            "good boy!": [("cheer",)], "go to the top left and dance": [("go", "top left"), ("dance",)],
            "go to the bottom left, then lie down": [("go", "bottom left"), ("laydown",)],
        })

    def test_french(self):
        self.check({"va en haut à gauche": [("go", "top left")], "Suis ma souris": [("follow",)], "assieds-toi sur Chrome": [("sit", "chrome")],
                    "ne bouge plus": [("stay",)], "pousse-toi": [("aside",)], "va en bas à droite et dors": [("go", "bottom right"), ("sleep",)]})

    def test_work_on_the_pc_is_not_taken_for_him(self):
        for text in ("open chrome", "go to youtube", "go to the top", "go to the bottom of the page", "go back", "move the window to the left", "make it bigger",
                     "click the top left button", "draw a dog in the top left", "run the script", "stop", "pause the video", "mute the video", "mute",
                     "sit on chrome and open youtube", "follow the instructions", "hide the taskbar", "jump to line 40", "put the computer to sleep",
                     "stay on this page", "go down", "come back to this later", "continue", "write good boy in notepad", ""):
            with self.subTest(text=text):
                self.assertEqual(parse(text), [])

    def test_while_working_only_what_can_be_nothing_else(self):
        for text in ("jump", "go left", "follow me", "hide", "run around", "come here", "plus grand", "stay", "go to the top left corner"):
            self.assertEqual(parse(text, busy=True), [], text)
        self.check({"get out of the way": [("aside",)], "hide yourself": [("hide",)], "go to the top left of the screen": [("go", "top left")]}, busy=True)

    def test_continue_means_him_only_when_he_is_paused(self):
        self.assertEqual(parse("continue please", paused=True), [("resume", "", "")])
        self.assertEqual(parse("come back", busy=True, hidden=True), [("show", "", "")])

    def test_every_command_can_be_done(self):
        for _, action, _ in dog_commands._PHRASES:
            self.assertIn(action, {*ACTIONS, "back", "pause", "resume", "mute", "unmute"})

    def test_questions_about_himself(self):
        for text, topic in {"How do I stop you?": "stop", "why are you paused?": "why", "where are you": "where", "how do I close you": "quit",
                            "how do I type to you": "talk", "what are your shortcuts": "keys", "how do I stop the music": "", "where are you from": ""}.items():
            self.assertEqual(topic_asked(text), topic, text)


class BodyTest(unittest.TestCase):
    def test_every_place_is_reached_and_on_the_screen(self):
        for scale in SIZES:
            geo = Geometry(1920, 1080, scale, int(212 * scale))
            for place in PLACES[:-1]:
                x, y = geo.spot(place)
                self.assertTrue(100 <= x + geo.dog_cx <= 1820, (scale, place))
                self.assertTrue(0 <= y + geo.pill_dy and y + geo.win_h <= 1080 - 40, (scale, place))
        for place in PLACES[:-1]:
            room = Room()
            self.assertTrue(room.dog.ask("go", place)[0])
            room.run(5)
            self.assertTrue(room.at(place), place)

    def test_he_stays_where_he_was_sent(self):
        room = Room()
        room.dog.ask("go", "top left")
        room.run(200)
        self.assertTrue(room.at("top left"))
        room.dog.ask("wander")
        self.assertNotIn("follow", room.run(200))
        self.assertFalse(room.at("top left"))

    def test_sequence(self):
        room = Room()
        for i, step in enumerate([("go", "top left"), ("dance",), ("go", "bottom right"), ("sleep",)]):
            self.assertTrue(room.dog.ask(*step, after=i > 0)[0])
        seen = [a for a in room.run(40) if a != "stand"]
        self.assertEqual(seen, ["leap", "dance", "leap", "sleep"])
        self.assertTrue(room.at("bottom right"))

    def test_a_new_place_replaces_the_old_one_but_a_trick_waits_for_arrival(self):
        room = Room()
        room.dog.ask("go", "bottom left")
        room.run(0.5)
        room.dog.ask("go", "top right")
        room.run(0.2)
        room.dog.ask("dance")
        self.assertIn("dance", room.run(4))
        self.assertTrue(room.at("top right"))

    def test_sits_on_the_window_that_was_named(self):
        room = Room()
        self.assertTrue(room.dog.ask("sit", window="Notepad")[0])
        room.run(3)
        self.assertEqual(room.dog.status()["doing"], "sitting on Notepad")
        self.assertEqual(room.dog.y + room.dog.geo.win_h - room.dog.geo.dangle, 400)
        room.wins[1].top, room.wins[1].left = 500, 600
        room.run(0.1)
        self.assertEqual(room.dog.y + room.dog.geo.win_h - room.dog.geo.dangle, 500)
        room.wins[1].minimized = True
        room.run(3)
        self.assertTrue(room.dog.on_ground)

    def test_naps_on_top_of_a_window(self):
        room = Room()
        room.dog.ask("sit", window="notepad")
        room.dog.ask("sleep")
        self.assertEqual([a for a in room.run(5) if a != "stand"], ["leap", "sit", "sleep"])
        self.assertEqual(room.dog.status()["doing"], "sleeping on notepad")
        self.assertEqual(room.dog.y + room.dog.geo.win_h, 412)
        room.wins[1].minimized = True
        room.run(3)
        self.assertTrue(room.dog.on_ground)

    def test_go_there_and_stay_does_not_stop_halfway(self):
        for ask in (("go", "top left"), ("sit", "", "notepad")):
            room = Room()
            room.dog.ask(*ask)
            room.run(0.3)
            self.assertTrue(room.dog.ask("stay")[0])
            room.run(3)
            self.assertTrue(room.at("top left") or room.dog.status()["doing"] == "sitting on notepad")

    def test_says_why_he_cannot_sit_there(self):
        for name, why in {"chrome": "no room", "word": "minimised", "calculator": "behind other windows", "spotify": "can't see a window"}.items():
            ok, said = Room().dog.ask("sit", window=name)
            self.assertFalse(ok, name)
            self.assertIn(why, said)
        self.assertTrue(Room().dog.ask("sit", window="window")[0])  # any: not the full-screen one in front

    def test_find_window_prefers_the_program_over_a_title(self):
        wins = [Win(1, "How to use Notepad - Google Chrome", "chrome", 0, 0, 9, 9), Win(2, "Untitled - Notepad", "notepad", 0, 0, 9, 9)]
        self.assertEqual(find_window("Notepad", wins).hwnd, 2)
        self.assertEqual(find_window("browser", wins).hwnd, 1)
        self.assertIsNone(find_window("excel", wins))

    def test_follows_the_pointer_and_never_covers_it(self):
        room = Room()
        room.dog.ask("follow")
        for x in (200, 1700, 900):
            room.pointer = (x, 500)
            room.run(6)
            gap = abs(room.dog.x + room.dog.geo.dog_cx - x)
            self.assertTrue(100 <= gap <= 160, (x, gap))
        room.dog.ask("stay")
        at = room.dog.x
        room.pointer = (1800, 500)
        room.run(3)
        self.assertEqual(room.dog.x, at)

    def test_work_comes_first(self):
        room = Room()
        room.dog.ask("dance")
        room.run(0.5)
        room.dog.set_mode("acting")
        self.assertEqual(room.dog.action, "stand")
        for trick in TRICKS:
            self.assertFalse(room.dog.ask(trick)[0], trick)
        self.assertTrue(room.dog.ask("go", "top left")[0])
        room.run(4)
        self.assertTrue(room.at("top left"))
        self.assertEqual(room.dog.sprite, "acting")

    def test_his_own_answer_does_not_end_what_was_asked(self):
        room = Room()
        room.dog.ask("sleep")
        room.dog.heard_himself()
        room.run(3, bubble=True)
        self.assertEqual(room.dog.action, "sleep")
        room.run(20)
        room.dog.heard_himself()  # much later he is spoken to
        self.assertEqual(room.dog.action, "stand")

    def test_works_while_he_listens_and_with_wandering_off(self):
        room = Room(wander=False)
        room.dog.set_mode("listening")
        self.assertEqual(set(room.run(60)), {"stand"})
        room.dog.ask("dance")
        self.assertIn("dance", room.run(1))

    def test_stop_ends_play(self):
        room = Room()
        room.dog.ask("follow")
        room.dog.ask("dance", after=True)
        room.dog.calm()
        self.assertEqual(set(room.run(4)), {"stand"})

    def test_sizes_keep_his_feet_where_they_are(self):
        room = Room()
        room.dog.ask("go", "bottom")
        room.run(4)
        for _ in range(2):
            self.assertTrue(room.dog.ask("bigger")[0])
            geo = Geometry(1920, 1080, room.dog.scale, int(212 * room.dog.scale))
            room.dog.resize(geo, SPRITES)
            self.assertAlmostEqual(room.dog.x + geo.dog_cx, 960, delta=2)
            self.assertAlmostEqual(room.dog.y + geo.win_h, 1080 - 46, delta=2)
        self.assertFalse(room.dog.ask("bigger")[0])

    def test_hides_after_saying_so_and_comes_back(self):
        room = Room()
        self.assertTrue(room.dog.ask("hide")[0])
        self.assertFalse(room.dog.hidden)
        room.run(3)
        self.assertTrue(room.dog.hidden)
        room.dog.ask("come")
        self.assertFalse(room.dog.hidden)

    def test_never_leaves_the_screen(self):
        room = Room()
        geo = room.dog.geo
        for _ in range(30000):
            room.run(0.04)
            self.assertTrue(geo.min_x <= room.dog.x <= geo.max_x and -200 < room.dog.y <= geo.ground_y, (room.dog.action, room.dog.x, room.dog.y))
        self.assertEqual({STATE_TO_SPRITE[m] for m in QUIET} - SPRITES, set())


class FakeOverlay:
    def __init__(self):
        self.asked, self.said, self.calmed, self.hidden = [], [], 0, False

    def ask(self, action, place="", window="", after=False):
        self.asked.append((action, place, window, after))
        return window != "chrome", "There's no room for me." if window == "chrome" else f"{action}!"

    def status(self):
        return {"visible": not self.hidden, "doing": "standing", "place": "bottom right"}

    def calm(self):
        self.calmed += 1

    def set_assistant_text(self, text, append=False):
        self.said.append(text)

    def __getattr__(self, _name):
        return lambda *a, **k: None


def make_agent(audio=None):
    bridge = MagicMock()
    bridge.execution_mode = "guide"
    agent = LiveComputerUseAgent(config=AppConfig(api_key="x"), bridge=bridge, overlay=FakeOverlay(), audio_io=audio)
    agent._active_session = AsyncMock()
    return agent


class AgentTest(unittest.IsolatedAsyncioTestCase):
    async def test_typed_words_move_him_without_a_model(self):
        agent = make_agent()
        await agent.send_user_text("go to the top left and dance")
        self.assertEqual(agent.overlay.asked, [("go", "top left", "", False), ("dance", "", "", True)])
        agent.bridge.capture_snapshot.assert_not_called()
        self.assertFalse(agent.goal_active)
        self.assertTrue(all(c.kwargs["turn_complete"] is False for c in agent._active_session.send_client_content.call_args_list))
        await agent.send_user_text("sit on chrome")
        self.assertEqual(agent.overlay.said[-1], "There's no room for me.")

    async def test_works_before_the_voice_model_is_connected(self):
        agent = make_agent()
        agent._active_session = None
        await agent.send_user_text("come here")
        self.assertEqual(agent.overlay.asked[0][0], "come")

    async def test_spoken_words_are_not_done_twice(self):
        agent = make_agent()
        self.assertTrue(await agent._dog_request("get bigger", spoken=True))
        self.assertTrue(await agent._dog_request("get bigger", spoken=True))  # the same words, seen again
        await agent._own_tool("dog_action", {"action": "bigger"})  # the voice model, for the same request
        self.assertEqual(len(agent.overlay.asked), 1)
        await agent._own_tool("dog_action", {"action": "smaller"})  # this time the model is first
        await agent._dog_request("get smaller", spoken=True)
        self.assertEqual(len(agent.overlay.asked), 2)
        await agent._own_tool("dog_action", {"action": "smaller"})
        self.assertEqual(len(agent.overlay.asked), 3)

    async def test_words_to_him_do_not_reach_the_running_task(self):
        agent = make_agent()
        agent._driver = MagicMock()
        await agent.send_user_text("get out of the way")
        agent._driver.steer.assert_not_called()
        self.assertEqual(agent.overlay.asked[0][0], "aside")
        await agent.send_user_text("use the blue one")
        agent._driver.steer.assert_called_once()

    async def test_heard_while_a_task_runs(self):
        agent = make_agent()
        agent._driver = MagicMock()
        buf = ["get out ", "of the way"]
        await agent._on_heard(buf)
        self.assertEqual((buf, agent.overlay.asked[0][0]), ([], "aside"))
        agent._driver.steer.assert_not_called()

    async def test_tools_are_answered_at_once_also_after_a_stop(self):
        agent = make_agent()
        agent._cancel_cooldown_until = time.monotonic() + 5
        calls = [T.SimpleNamespace(id=str(i), name="dog_action", args=a) for i, a in enumerate([{"action": "go", "place": "left"}, {"action": "sleep"}])]
        async with agent._action_lock:  # something else is using the mouse
            await asyncio.wait_for(agent._handle_tool_calls(agent._active_session, calls), 2)
        self.assertEqual(agent.overlay.asked, [("go", "left", "", False), ("sleep", "", "", True)])
        sent = agent._active_session.send_tool_response.call_args.kwargs["function_responses"]
        self.assertEqual([r.response["status"] for r in sent], ["DONE", "DONE"])

    async def test_a_move_in_looser_words_leaves_no_task_open(self):
        agent = make_agent()
        call = T.SimpleNamespace(id="1", name="dog_action", args={"action": "go", "place": "top left"})
        agent._begin_goal("could you scoot over to the upper left")
        await agent._handle_tool_calls(agent._active_session, [call])
        self.assertFalse(agent.goal_active)
        agent._begin_goal("draw a house")
        agent.goal_step_count = 2
        await agent._handle_tool_calls(agent._active_session, [call])
        self.assertTrue(agent.goal_active)

    async def test_knows_why_he_is_paused_and_what_stopped_him(self):
        agent = make_agent()
        agent.toggle_manual_pause()
        await agent.send_user_text("why are you paused?")
        self.assertIn("F6", agent.overlay.said[-1])
        await agent.send_user_text("continue")
        self.assertFalse(agent._manual_paused)
        agent.handle_double_esc()
        await agent.send_user_text("why did you stop?")
        self.assertIn("Esc twice", agent.overlay.said[-1])
        self.assertEqual(agent.overlay.calmed, 1)

    async def test_more_power_only_on_the_users_own_words(self):
        agent = make_agent()
        self.assertEqual((await agent._own_tool("own_setting", {"setting": "mode", "value": "drive"}))["status"], "NOT_DONE")
        self.assertEqual(agent.bridge.execution_mode, "guide")
        agent._record_user_utterance("switch to drive mode")
        self.assertEqual((await agent._own_tool("own_setting", {"setting": "mode", "value": "drive"}))["status"], "DONE")
        self.assertEqual(agent.bridge.execution_mode, "drive")
        agent.toggle_manual_pause()
        self.assertEqual((await agent._own_tool("own_setting", {"setting": "paused", "value": "off"}))["status"], "NOT_DONE")
        self.assertTrue(agent._manual_paused)

    async def test_microphone(self):
        agent = make_agent()
        self.assertIn("off in this session", (await agent._own_tool("about_yourself", {}))["microphone"])
        self.assertFalse((await agent._dog_do("mute"))[0])
        audio = T.SimpleNamespace(muted=False, ptt_mode=False, speaker_enabled=False)
        audio.set_muted = lambda m: setattr(audio, "muted", m)
        agent = make_agent(audio)
        await agent.send_user_text("mute yourself")
        self.assertTrue(audio.muted)
        self.assertEqual(agent.about_yourself()["microphone"], "muted")

    async def test_the_voice_model_has_the_same_abilities(self):
        tools = {d.name: d for d in _build_tools(False)[0].function_declarations}
        self.assertLessEqual(_OWN_TOOLS, set(tools))
        self.assertEqual(tools["dog_action"].parameters.properties["action"].enum, list(ACTIONS))
        for name in _OWN_TOOLS:
            self.assertIn(name, SYSTEM_INSTRUCTION)

    async def test_what_he_says_about_his_keys_is_true(self):
        main = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
        said = " ".join(dog_commands.controls().values()) + dog_commands.controls(ptt=True)["microphone"]
        for key in ("F6", "F7", "F8", "F9", "F10", "Ctrl+Alt+Esc"):
            self.assertIn(key, said)
            self.assertIn(f'"{key.lower()}"', main)
        overlay = (Path(__file__).resolve().parents[1] / "avatar_overlay.py").read_text(encoding="utf-8")
        for label in ("Pause", "Stop", "💬", "Cycle mode", "Close avatar", "Size"):
            self.assertIn(label, overlay)


class ClicksTest(unittest.TestCase):
    def test_the_agents_clicks_go_through_him(self):
        seen = []
        with patch.object(win_input, "make_way", lambda x, y: seen.append((x, y))), patch.object(win_input, "_send_records", lambda r: len(r)), \
                patch.object(win_input.time, "sleep"):
            sender = win_input.WinInputSender()
            sender.click_mouse(10, 20)
            sender.drag_mouse(30, 40, 50, 60, duration=0.01)
            sender.scroll_mouse(-120, 70, 80)
        self.assertEqual(seen, [(10, 20), (30, 40), (70, 80)])

    def test_a_fault_in_the_dog_never_loses_a_click(self):
        def broken(_x, _y):
            raise RuntimeError
        with patch.object(win_input, "make_way", broken):
            win_input.clear_the_way(1, 2)


class SettingsTest(unittest.TestCase):
    def test_kept_place_is_used_at_the_next_start(self):
        saved = json.loads('{"size": 1.25, "place": "top left", "wander": false}')
        dog = DogBody(Geometry(1920, 1080, saved["size"], 265), SPRITES, wander=saved["wander"], home=saved["place"])
        self.assertEqual((dog.x, dog.y), dog.geo.spot("top left"))
        self.assertEqual(DogBody(Geometry(1920, 1080), SPRITES, home="nonsense").home, None)


if __name__ == "__main__":
    unittest.main()
