"""Unit tests for Freefall-inspired v12 features: InstantCommandParser, StreamingTaskPlanner, AppNotes, Telemetry, and Guide Mode."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from instant_commands import InstantCommandParser
from schemas import ActionType, Decision, ScreenSnapshot
from streaming_planner import parse_planner_command_line
from telemetry_and_notes import AppNotesStore, SixClockTelemetry
from win_bridge import WindowsBridge


class TestFreefallV12(unittest.TestCase):
    def test_instant_command_parser_and_repeat(self) -> None:
        p = InstantCommandParser()

        o1 = p.parse("scroll down")
        self.assertIsNotNone(o1)
        self.assertEqual(o1.suggested_action, ActionType.SCROLL)
        self.assertEqual(o1.scroll_delta, -450)

        # "again" repeats the previous instant command
        o2 = p.parse("again")
        self.assertIsNotNone(o2)
        self.assertEqual(o2.scroll_delta, -450)

        o3 = p.parse("next tab")
        self.assertEqual(o3.hotkey, ["ctrl", "tab"])

        o4 = p.parse("press ctrl+shift+i")
        self.assertEqual(o4.hotkey, ["ctrl", "shift", "i"])

        o5 = p.parse("type hello world")
        self.assertEqual(o5.suggested_action, ActionType.TYPE)
        self.assertEqual(o5.text_to_type, "hello world")

        o6 = p.parse("open notepad")
        self.assertEqual(o6.app_or_url, "notepad.exe")

        # Complex multi-step sentences must return None (go to LLM)
        self.assertIsNone(p.parse("go play geoguessr and guess south korea"))

    def test_streaming_planner_line_grammar(self) -> None:
        k1, v1 = parse_planner_command_line('click_dom 14 "Submit Order"')
        self.assertEqual(k1, "browser_click_dom")
        self.assertEqual(v1["dom_id"], 14)

        k2, v2 = parse_planner_command_line('type_dom 3 "cats" enter')
        self.assertEqual(k2, "browser_type_dom")
        self.assertTrue(v2["press_enter"])

        k3, v3 = parse_planner_command_line('click_id 48 "حذف ملف الطفل"')
        self.assertEqual(k3, "obs")
        self.assertEqual(v3.candidate_element_ids, [48])
        self.assertEqual(v3.target_description, "حذف ملف الطفل")

        k4, v4 = parse_planner_command_line("press ctrl+z")
        self.assertEqual(k4, "obs")
        self.assertEqual(v4.hotkey, ["ctrl", "z"])

        k5, v5 = parse_planner_command_line('done "All rows cleared"')
        self.assertEqual(k5, "done")
        self.assertEqual(v5, "All rows cleared")

    def test_app_notes_strict_per_app_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = AppNotesStore(path=str(Path(td) / "app_notes.json"))
            store.add_note("paint", "Always click Select before Delete")
            store.add_note("chrome", "Stay on active tab")

            paint_blk = store.format_for_window("Sans titre - Paint")
            self.assertIn("Always click Select", paint_blk)
            self.assertNotIn("Stay on active tab", paint_blk)

            # Reload from disk
            store2 = AppNotesStore(path=str(Path(td) / "app_notes.json"))
            self.assertIn("Stay on active tab", store2.format_for_window("GitHub - Google Chrome"))
            self.assertEqual(store2.format_for_window("Notepad"), "")

    def test_six_clock_telemetry_writes_jsonl_and_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tel = SixClockTelemetry(log_dir=td)
            rec = tel.record("click", "Save", "EXECUTED", observation_ms=45, decision_ms=2, dispatch_ms=18, app_response_ms=250)
            self.assertEqual(rec["total_ms"], 315.0)
            self.assertTrue(tel.path.exists())
            tbl = tel.format_summary_table()
            self.assertIn("click", tbl)
            self.assertIn("315", tbl)

    def test_guide_mode_highlights_hud_without_clicking_os(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge.dry_run = False
        bridge.execution_mode = "guide"
        bridge.human_guard = None
        bridge.screen_hud = MagicMock()
        bridge._pyautogui = MagicMock()

        snap = ScreenSnapshot(timestamp=1.0, window_title="Chrome", width=1920, height=1080, dom_hash="h1")
        dec = Decision(action=ActionType.CLICK, x_norm=500, y_norm=500, target_label="Export PDF")
        ok, msg = bridge.execute(dec, snap)
        self.assertTrue(ok)
        self.assertIn("[GUIDE]", msg)
        bridge.screen_hud.show_annotation.assert_called_once()
        bridge._pyautogui.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
