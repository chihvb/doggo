"""Unit tests for v14 speed, accuracy, and generalization upgrades."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from config import AppConfig
from schemas import ActionType, BoundingBox, BrowserDOMElement, Decision, SafetyTier, ScreenSnapshot, UIElement
from win_bridge import WindowsBridge, rank_uia_elements
import win_input


class TestV14Upgrades(unittest.TestCase):
    def test_config_v14_defaults(self) -> None:
        cfg = AppConfig(api_key="test")
        self.assertEqual(cfg.system2_model, "gemini-3.1-flash-lite")
        self.assertGreaterEqual(cfg.max_elements, 90)
        self.assertTrue(cfg.adaptive_settle)
        self.assertLessEqual(cfg.snapshot_reuse_max_age_sec, 0.5)

    def test_win_input_unicode_type_handles_spaces_accents_arabic(self) -> None:
        sender = win_input.WinInputSender()
        sent_batches = []

        def _fake_send(records):
            sent_batches.append(records)
            return len(records)

        with patch.object(win_input, "_send_records", side_effect=_fake_send):
            sender.type_text("hello world café السلام", gap_ms=0)

        # Every single character including space, accent, and Arabic sent via KEYEVENTF_UNICODE with wVk=0
        self.assertEqual(len(sent_batches), len("hello world café السلام"))
        space_batch = sent_batches[5]
        self.assertEqual(len(space_batch), 2)  # down + up
        self.assertEqual(space_batch[0].union.ki.wVk, 0)
        self.assertEqual(space_batch[0].union.ki.wScan, ord(" "))
        self.assertTrue(space_batch[0].union.ki.dwFlags & win_input.KEYEVENTF_UNICODE)

    def test_rank_uia_elements_prioritizes_interactive_over_huge_containers(self) -> None:
        elements = []
        # 100 huge generic Pane containers first in tree order
        for i in range(100):
            elements.append(
                UIElement(
                    id=i + 1,
                    name=f"Container {i}",
                    control_type="Pane",
                    bbox=BoundingBox(left=0, top=0, right=1900, bottom=1000),
                    is_enabled=True,
                )
            )
        # Real interactive buttons/edits at the end of the tree (would be dropped by raw 55 truncation!)
        elements.append(
            UIElement(
                id=101,
                name="Send Email",
                control_type="Button",
                bbox=BoundingBox(left=100, top=80, right=220, bottom=115),
                is_enabled=True,
            )
        )
        elements.append(
            UIElement(
                id=102,
                name="Search mail",
                control_type="Edit",
                bbox=BoundingBox(left=250, top=40, right=650, bottom=72),
                is_enabled=True,
            )
        )

        ranked = rank_uia_elements(elements, max_elements=20)
        self.assertEqual(len(ranked), 20)
        names = {e.name for e in ranked}
        self.assertIn("Send Email", names)
        self.assertIn("Search mail", names)
        self.assertEqual([e.id for e in ranked], list(range(1, 21)))

    def test_win_bridge_wait_for_change_and_key_sequence_stub(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge.dry_run = True
        bridge.execution_mode = "drive"
        bridge._mss_mod = None
        bridge._last_thumb = None
        bridge.human_guard = None
        changed, elapsed_ms = bridge.wait_for_change(timeout_sec=0.08, min_wait_sec=0.01)
        self.assertIsInstance(changed, bool)
        self.assertGreaterEqual(elapsed_ms, 5.0)
        ok, msg = bridge.execute_key_sequence(["down", "left", "up", "left"], interval_ms=20)
        self.assertTrue(ok)
        self.assertIn("down -> left -> up -> left", msg)

    def test_execution_profile_and_pre_aim_filtering(self) -> None:
        import ast
        from pathlib import Path

        la_src = Path("live_agent.py").read_text(encoding="utf-8")
        self.assertIn("def detect_execution_profile(", la_src)
        self.assertIn("def should_pre_aim_spatial(", la_src)
        self.assertIn('name="press_key_sequence"', la_src)
        self.assertIn("observation_ms=obs_ms", la_src)
        tree = ast.parse(la_src)
        ns = {
            "Optional": object,
            "ScreenSnapshot": ScreenSnapshot,
            "Decision": Decision,
            "ActionType": ActionType,
        }
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in {"_CANVAS_GAME_HINTS", "_GENERIC_SPATIAL_LABELS"}:
                        exec(compile(ast.Module([node], []), "<test>", "exec"), ns)
            elif isinstance(node, ast.FunctionDef) and node.name in {"detect_execution_profile", "should_pre_aim_spatial"}:
                exec(compile(ast.Module([node], []), "<test>", "exec"), ns)

        paint_snap = ScreenSnapshot(
            timestamp=1.0, window_title="Sans titre - Paint", width=1920, height=1080, dom_hash="p1"
        )
        dom_snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Inbox - Gmail - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="d1",
            dom_elements=[BrowserDOMElement(dom_id=1, tag="button", name="Compose", x=100, y=100)],
        )
        self.assertEqual(ns["detect_execution_profile"](paint_snap), "canvas_game")
        self.assertEqual(ns["detect_execution_profile"](dom_snap), "browser_dom")

        generic_click = Decision(action=ActionType.CLICK, target_label="Canvas Area", safety_tier=SafetyTier.SAFE)
        specific_click = Decision(action=ActionType.CLICK, target_label="Tiny Gear Icon", safety_tier=SafetyTier.SAFE)
        self.assertFalse(ns["should_pre_aim_spatial"](generic_click))
        self.assertTrue(ns["should_pre_aim_spatial"](specific_click))


if __name__ == "__main__":
    unittest.main()
