"""Unit tests for app/window matching, URL detection and focus/launch reuse logic."""

from __future__ import annotations

from typing import Optional
import time
import unittest
from unittest import mock

import win_bridge
from decisions_model import HybridDecisionsModel
from schemas import (
    ActionType,
    LiveObservation,
    ScreenSnapshot,
    StepRecord,
    WindowInfo,
)


def _win(hwnd: int, title: str, minimized: bool = False) -> WindowInfo:
    return WindowInfo(hwnd=hwnd, title=title, is_minimized=minimized)


class TestWindowMatching(unittest.TestCase):
    def _match(self, query: str, windows: list[WindowInfo], stems: dict[int, str]) -> list[WindowInfo]:
        with mock.patch.object(win_bridge, "_window_process_stem", side_effect=lambda h: stems.get(h, "")):
            return win_bridge.match_windows(query, windows)

    def test_fold_text_and_url_detection(self) -> None:
        self.assertEqual(win_bridge._fold_text("  Paramètres  "), "parametres")
        self.assertTrue(win_bridge._is_url_target("https://jspaint.app"))
        self.assertTrue(win_bridge._is_url_target("www.google.com"))
        self.assertTrue(win_bridge._is_url_target("jspaint.app"))
        self.assertTrue(win_bridge._is_url_target("localhost:3000"))
        self.assertFalse(win_bridge._is_url_target("notepad.exe"))
        self.assertFalse(win_bridge._is_url_target("chrome"))
        self.assertFalse(win_bridge._is_url_target("notes.txt"))
        self.assertFalse(win_bridge._is_url_target("ms-settings:display"))

    def test_app_token_detection(self) -> None:
        self.assertTrue(win_bridge._is_app_token("OpenCode"))
        self.assertTrue(win_bridge._is_app_token("notepad.exe"))
        self.assertTrue(win_bridge._is_app_token("chrome"))
        self.assertFalse(win_bridge._is_app_token(r"C:\Windows\notepad.exe"))
        self.assertFalse(win_bridge._is_app_token("ms-settings:display"))
        self.assertFalse(win_bridge._is_app_token("rapport.pdf"))

    def test_process_match_finds_localized_notepad_title(self) -> None:
        wins = [_win(1, "Sans titre - Bloc-notes"), _win(2, "OpenCode")]
        res = self._match("Notepad", wins, {1: "notepad", 2: "opencode"})
        self.assertEqual([w.hwnd for w in res], [1])

    def test_process_match_beats_title_substring_for_settings(self) -> None:
        wins = [_win(1, "Settings - Google Chrome"), _win(2, "Paramètres")]
        stems = {1: "chrome", 2: "applicationframehost"}
        res = self._match("Settings", wins, stems)
        self.assertEqual(res[0].hwnd, 2)
        # Accent-insensitive query still prefers the real Settings app
        res2 = self._match("parametres", wins, stems)
        self.assertEqual(res2[0].hwnd, 2)

    def test_explorer_folder_window_matched_by_process(self) -> None:
        wins = [_win(1, "Téléchargements"), _win(2, "Sans titre - Paint - Google Chrome")]
        res = self._match("File Explorer", wins, {1: "explorer", 2: "chrome"})
        self.assertEqual([w.hwnd for w in res], [1])

    def test_code_query_does_not_match_opencode(self) -> None:
        wins = [_win(1, "OpenCode"), _win(2, "live_agent.py - Visual Studio Code")]
        res = self._match("code", wins, {1: "opencode", 2: "code"})
        self.assertEqual([w.hwnd for w in res], [2])

    def test_exact_title_match_ranks_first(self) -> None:
        wins = [_win(1, "Inbox - Google Chrome"), _win(2, "Google Chrome"), _win(3, "OpenCode")]
        res = self._match("Google Chrome", wins, {1: "chrome", 2: "chrome", 3: "opencode"})
        self.assertEqual(res[0].hwnd, 2)

    def test_minimized_window_still_matched(self) -> None:
        wins = [_win(1, "OpenCode", minimized=True)]
        res = self._match("OpenCode", wins, {1: "opencode"})
        self.assertEqual([w.hwnd for w in res], [1])

    def test_no_match_returns_empty(self) -> None:
        wins = [_win(1, "OpenCode")]
        res = self._match("Photoshop", wins, {1: "opencode"})
        self.assertEqual(res, [])

    def test_launch_app_reuses_existing_window_instead_of_spawning(self) -> None:
        wins = [_win(7, "OpenCode")]
        with mock.patch.object(win_bridge, "list_open_windows", return_value=wins), \
                mock.patch.object(win_bridge, "_window_process_stem", return_value="opencode"), \
                mock.patch.object(win_bridge, "_focus_window_hwnd", return_value=(True, "activated")) as m_focus, \
                mock.patch.object(win_bridge.WindowsBridge, "_spawn_target") as m_spawn:
            ok, msg = win_bridge.WindowsBridge._launch_app("OpenCode")
        self.assertTrue(ok)
        m_focus.assert_called_once_with(7, "OpenCode")
        m_spawn.assert_not_called()
        self.assertIn("Reused existing window 'OpenCode'", msg)

    def test_launch_url_reuses_existing_browser_window(self) -> None:
        wins = [_win(3, "Nouvel onglet - Google Chrome")]
        with mock.patch.object(win_bridge, "list_open_windows", return_value=wins), \
                mock.patch.object(win_bridge, "_window_process_stem", return_value="chrome"), \
                mock.patch.object(win_bridge.WindowsBridge, "_open_url_in_browser_window",
                                  return_value=(True, "opened in tab")) as m_open, \
                mock.patch.object(win_bridge.WindowsBridge, "_spawn_target") as m_spawn:
            ok, msg = win_bridge.WindowsBridge._launch_app("https://jspaint.app")
        self.assertTrue(ok)
        m_open.assert_called_once()
        m_spawn.assert_not_called()
        self.assertIn("opened in tab", msg)

    def test_launch_url_spawns_when_no_browser_open(self) -> None:
        wins = [_win(3, "OpenCode")]
        with mock.patch.object(win_bridge, "list_open_windows", return_value=wins), \
                mock.patch.object(win_bridge, "_window_process_stem", return_value="opencode"), \
                mock.patch.object(win_bridge.WindowsBridge, "_spawn_target",
                                  return_value=(True, "Launched via ShellExecute.")) as m_spawn:
            ok, msg = win_bridge.WindowsBridge._launch_app("https://jspaint.app")
        self.assertTrue(ok)
        m_spawn.assert_called_once_with("https://jspaint.app")
        self.assertIn("Launched", msg)

    def test_focus_window_no_match_lists_open_windows(self) -> None:
        wins = [_win(1, "OpenCode")]
        with mock.patch.object(win_bridge, "list_open_windows", return_value=wins), \
                mock.patch.object(win_bridge, "_window_process_stem", return_value="opencode"):
            ok, msg = win_bridge.WindowsBridge._focus_window("Photoshop", wins)
        self.assertFalse(ok)
        self.assertIn("No open window matching 'Photoshop'", msg)
        self.assertIn("OpenCode", msg)

    def test_focus_window_already_foreground_message(self) -> None:
        wins = [_win(1, "OpenCode")]
        with mock.patch.object(win_bridge, "list_open_windows", return_value=wins), \
                mock.patch.object(win_bridge, "_window_process_stem", return_value="opencode"), \
                mock.patch.object(win_bridge, "_focus_window_hwnd", return_value=(True, "already_foreground")):
            ok, msg = win_bridge.WindowsBridge._focus_window("OpenCode", wins)
        self.assertTrue(ok)
        self.assertIn("already in the foreground", msg)


class TestSwitchLoopGuard(unittest.TestCase):
    def _snap(self) -> ScreenSnapshot:
        return ScreenSnapshot(
            timestamp=time.time(),
            window_title="OpenCode",
            process_name="opencode",
            width=1920,
            height=1080,
            dom_hash="same_hash",
        )

    def test_repeated_focus_on_unchanged_state_escalates(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = self._snap()
        obs = LiveObservation(
            screen_summary="Focusing OpenCode",
            suggested_action=ActionType.FOCUS_WINDOW,
            window_title_query="OpenCode",
            target_description="OpenCode",
            confidence=0.95,
        )
        history = []
        for i in range(2):
            dec = model.decide("Open OpenCode", snap, obs, history)
            self.assertEqual(dec.action, ActionType.FOCUS_WINDOW)
            history.append(
                StepRecord(
                    step_index=i + 1,
                    timestamp=time.time(),
                    dom_hash=snap.dom_hash,
                    window_title=snap.window_title,
                    observation=obs,
                    decision=dec,
                    executed=True,
                )
            )
        blocked = model.decide("Open OpenCode", snap, obs, history)
        self.assertEqual(blocked.action, ActionType.ASK_USER)
        self.assertIn("repeated", blocked.reason)

    def test_repeated_focus_after_state_change_is_allowed(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = self._snap()
        obs = LiveObservation(
            screen_summary="Focusing OpenCode",
            suggested_action=ActionType.FOCUS_WINDOW,
            window_title_query="OpenCode",
            target_description="OpenCode",
            confidence=0.95,
        )
        history = [
            StepRecord(
                step_index=1,
                timestamp=time.time(),
                dom_hash="old_hash",
                window_title="Chrome",
                observation=obs,
                decision=model.decide("Open OpenCode", snap, obs, []),
                executed=True,
            )
        ]
        dec = model.decide("Open OpenCode", snap, obs, history)
        self.assertEqual(dec.action, ActionType.FOCUS_WINDOW)


class _FakePyAutoGUI:
    KEYBOARD_KEYS = ["w", "a", "s", "d", "space", "up", "down", "left", "right", "esc", "enter", "ctrl"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def keyDown(self, key: str) -> None:  # noqa: N802 - mirrors pyautogui API
        self.calls.append(("down", key))

    def keyUp(self, key: str) -> None:  # noqa: N802 - mirrors pyautogui API
        self.calls.append(("up", key))


class _FakeInputSender:
    """Stand-in for WinInputSender that records calls instead of sending real input."""

    def __init__(self) -> None:
        self.calls: list = []
        self.modifier_guard_called = False

    def modifier_guard(self) -> None:
        self.modifier_guard_called = True

    def press_key(self, key: str) -> None:
        self.calls.append(("down", key))

    def release_key(self, key: str) -> None:
        self.calls.append(("up", key))

    def hotkey(self, keys: list[str]) -> None:
        for k in keys:
            self.press_key(k)
        for k in reversed(keys):
            self.release_key(k)

    def move_mouse(self, x: int, y: int) -> None:
        self.calls.append(("move", x, y))

    def click_mouse(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        self.calls.append(("click", button, x, y, double))

    def drag_mouse(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.35) -> None:
        self.calls.append(("drag", x1, y1, x2, y2))

    def type_text(self, text: str, gap_ms: int = 15, max_chars: int = 1000) -> None:
        self.calls.append(("type", text))

    def scroll_mouse(self, delta: int, x: Optional[int] = None, y: Optional[int] = None) -> None:
        self.calls.append(("scroll", delta, x, y))

    def release_all(self) -> list[str]:
        self.calls.append(("release_all",))
        return []

    def held(self) -> list[str]:
        return []


class TestHotkeyHold(unittest.TestCase):
    def test_aliases_and_hold_durations(self) -> None:
        self.assertEqual(
            win_bridge._normalize_hotkey_keys(["Escape", " Return ", "space", "pgup", ""]),
            ["esc", "enter", "space", "pageup"],
        )
        self.assertEqual(win_bridge._hold_seconds_for_keys(["w"]), win_bridge._HOLD_SECONDS_MOVE)
        self.assertEqual(win_bridge._hold_seconds_for_keys(["space"]), win_bridge._HOLD_SECONDS_MOVE)
        self.assertEqual(win_bridge._hold_seconds_for_keys(["up"]), win_bridge._HOLD_SECONDS_MOVE)
        self.assertEqual(win_bridge._hold_seconds_for_keys(["f"]), win_bridge._HOLD_SECONDS_CHAR)
        self.assertEqual(win_bridge._hold_seconds_for_keys(["delete"]), win_bridge._HOLD_SECONDS_KEY)
        self.assertEqual(win_bridge._hold_seconds_for_keys(["ctrl", "a"]), win_bridge._HOLD_SECONDS_CHORD)

    def test_single_key_is_held_between_keydown_and_keyup(self) -> None:
        fake = _FakePyAutoGUI()
        sleeps: list[float] = []
        real_sleep = win_bridge.time.sleep

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            real_sleep(0)

        with mock.patch.object(win_bridge.time, "sleep", side_effect=fake_sleep):
            sent, hold = win_bridge._send_single_key_with_hold(fake, "w")
        self.assertTrue(sent)
        self.assertEqual(hold, win_bridge._HOLD_SECONDS_MOVE)
        self.assertEqual(fake.calls, [("down", "w"), ("up", "w")])
        self.assertEqual(sleeps, [win_bridge._HOLD_SECONDS_MOVE])

    def test_unknown_single_key_falls_back_without_pressing(self) -> None:
        fake = _FakePyAutoGUI()
        sent, hold = win_bridge._send_single_key_with_hold(fake, "definitely-not-a-key")
        self.assertFalse(sent)
        self.assertEqual(hold, 0.0)
        self.assertEqual(fake.calls, [])

    def test_keyboard_action_uses_hold_for_single_key_and_reports_it(self) -> None:
        from schemas import Decision

        fake_sender = _FakeInputSender()
        bridge = win_bridge.WindowsBridge.__new__(win_bridge.WindowsBridge)
        bridge.execution_mode = "live"
        bridge.dry_run = False
        bridge._input_sender = fake_sender
        bridge._mouse_duration = lambda: 0.0
        bridge.human_guard = None
        bridge.screen_hud = None
        snap = ScreenSnapshot(
            timestamp=time.time(),
            width=1920,
            height=1080,
            window_title="2048 - Google Chrome",
            dom_hash="h",
        )
        with mock.patch.object(win_bridge.time, "sleep", lambda s: None):
            ok, msg = bridge.execute(Decision(action=ActionType.HOTKEY, hotkey=["up"]), snap)
        self.assertTrue(ok)
        self.assertIn("up", msg)
        self.assertIn("tagged SendInput", msg)
        self.assertEqual(fake_sender.calls, [("down", "up"), ("up", "up")])
        self.assertTrue(fake_sender.modifier_guard_called)


class TestInputRouting(unittest.TestCase):
    def test_overlay_snapshot_falls_back_to_last_real_window(self) -> None:
        self.assertEqual(
            win_bridge.resolve_input_window_title("GeminiLiveAvatarOverlay", "Minecraft Classic - Google Chrome"),
            "Minecraft Classic - Google Chrome",
        )
        self.assertEqual(
            win_bridge.resolve_input_window_title("GeminiLiveTextChat", "Sans titre - Paint - Google Chrome"),
            "Sans titre - Paint - Google Chrome",
        )
        # A real window title is kept as-is; Desktop is a real screen, not an overlay.
        self.assertEqual(
            win_bridge.resolve_input_window_title("Minecraft Classic - Google Chrome", "Other"),
            "Minecraft Classic - Google Chrome",
        )
        self.assertEqual(win_bridge.resolve_input_window_title("Desktop", "Paint"), "Desktop")

    def test_ensure_input_target_reactivates_observed_window_behind_overlay(self) -> None:
        bridge = win_bridge.WindowsBridge.__new__(win_bridge.WindowsBridge)
        bridge._last_real_window_title = "Minecraft Classic - Google Chrome"
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="GeminiLiveAvatarOverlay",
            width=1920,
            height=1080,
            dom_hash="h",
            open_windows=[_win(222, "Minecraft Classic - Google Chrome")],
        )
        with mock.patch.object(win_bridge, "_get_foreground_hwnd", return_value=999), \
                mock.patch.object(win_bridge, "_focus_window_hwnd", return_value=(True, "activated")) as focus:
            ok, note = bridge._ensure_input_target_foreground(snap)
        self.assertTrue(ok)
        focus.assert_called_once_with(222, "Minecraft Classic - Google Chrome")
        self.assertIn("Re-activated 'Minecraft Classic - Google Chrome'", note)

    def test_ensure_input_target_noop_when_target_already_foreground(self) -> None:
        bridge = win_bridge.WindowsBridge.__new__(win_bridge.WindowsBridge)
        bridge._last_real_window_title = ""
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Minecraft Classic - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h",
            open_windows=[_win(222, "Minecraft Classic - Google Chrome")],
        )
        with mock.patch.object(win_bridge, "_get_foreground_hwnd", return_value=222), \
                mock.patch.object(win_bridge, "_focus_window_hwnd") as focus:
            ok, note = bridge._ensure_input_target_foreground(snap)
        self.assertTrue(ok)
        self.assertEqual(note, "")
        focus.assert_not_called()

    def test_execute_refuses_to_send_input_when_target_cannot_be_activated(self) -> None:
        from schemas import Decision

        fake = _FakePyAutoGUI()
        bridge = win_bridge.WindowsBridge.__new__(win_bridge.WindowsBridge)
        bridge.execution_mode = "live"
        bridge.dry_run = False
        bridge._pyautogui = fake
        bridge._mouse_duration = lambda: 0.0
        bridge.human_guard = None
        bridge.screen_hud = None
        bridge._last_real_window_title = "Minecraft Classic - Google Chrome"
        snap = ScreenSnapshot(
            timestamp=1.0,
            width=1920,
            height=1080,
            window_title="Minecraft Classic - Google Chrome",
            dom_hash="h",
            open_windows=[_win(222, "Minecraft Classic - Google Chrome")],
        )
        with mock.patch.object(win_bridge, "_get_foreground_hwnd", return_value=999), \
                mock.patch.object(win_bridge, "_focus_window_hwnd", return_value=(False, "refused")):
            ok, msg = bridge.execute(Decision(action=ActionType.HOTKEY, hotkey=["w"]), snap)
        self.assertFalse(ok)
        self.assertIn("Refused to send input", msg)
        self.assertEqual(fake.calls, [])


class TestVisualChangeDetection(unittest.TestCase):
    @staticmethod
    def _bridge() -> win_bridge.WindowsBridge:
        bridge = win_bridge.WindowsBridge.__new__(win_bridge.WindowsBridge)
        bridge._last_thumb = None
        return bridge

    def test_thin_pencil_stroke_counts_as_visual_change(self) -> None:
        import numpy as np
        from PIL import Image

        bridge = self._bridge()
        white = Image.new("RGB", (1920, 1080), (255, 255, 255))
        ratio0, _blocks0 = bridge._compute_frame_diff(white)
        self.assertEqual(ratio0, 1.0)
        arr = np.asarray(white).copy()
        arr[300, 288:384] = (0, 0, 0)  # 1px black Pencil stroke, 96px long
        line = Image.fromarray(arr)
        _ratio1, blocks1 = bridge._compute_frame_diff(line)
        self.assertGreaterEqual(blocks1, 8)
        ratio2, blocks2 = bridge._compute_frame_diff(line)
        self.assertEqual(ratio2, 0.0)
        self.assertEqual(blocks2, 0)

    def test_caret_sized_speck_does_not_count_as_visual_change(self) -> None:
        import numpy as np
        from PIL import Image

        bridge = self._bridge()
        white = Image.new("RGB", (1920, 1080), (255, 255, 255))
        bridge._compute_frame_diff(white)
        arr = np.asarray(white).copy()
        arr[300:316, 500] = (0, 0, 0)  # 1x16 px blinking caret
        _ratio, blocks = bridge._compute_frame_diff(Image.fromarray(arr))
        self.assertLess(blocks, 8)

    def test_snapshots_differ_uses_blocks_for_canvas_edits(self) -> None:
        from schemas import snapshots_differ

        base = ScreenSnapshot(timestamp=1.0, width=1920, height=1080, dom_hash="h")
        minor = ScreenSnapshot(timestamp=2.0, width=1920, height=1080, dom_hash="h", visual_change_blocks=3)
        stroke = ScreenSnapshot(timestamp=2.0, width=1920, height=1080, dom_hash="h", visual_change_blocks=12)
        dom = ScreenSnapshot(timestamp=2.0, width=1920, height=1080, dom_hash="h2")
        self.assertFalse(snapshots_differ(base, minor))
        self.assertTrue(snapshots_differ(base, stroke))
        self.assertTrue(snapshots_differ(base, dom))


if __name__ == "__main__":
    unittest.main()
