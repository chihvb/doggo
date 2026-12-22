"""Unit tests for PlaybookMemory and DecisionsModel System 2 escalation logic."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from decisions_model import HybridDecisionsModel
from schemas import ActionType, Decision, SafetyTier
from system2_learner import LessonItem, PlaybookMemory


class TestSystem2Playbook(unittest.TestCase):
    def test_playbook_upsert_dedup_and_retrieve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pb_path = str(Path(tmp) / "playbook.json")
            mem = PlaybookMemory(path=pb_path, max_rules_per_app=3)
            added = mem.upsert_lessons(
                [
                    LessonItem(app_key="YouTube", rule="Scroll down 600px past top sponsored results before clicking a playlist."),
                    LessonItem(app_key="global", rule="Press k to pause YouTube and f for fullscreen."),
                ],
                source_goal="Play Deep House on YouTube",
            )
            self.assertEqual(added, 2)

            # Near-duplicate should merge rather than add a duplicate entry
            added2 = mem.upsert_lessons(
                [
                    LessonItem(app_key="youtube", rule="Scroll down 600px past top sponsored results before clicking a playlist!"),
                ],
                source_goal="Play Pusha T",
            )
            self.assertEqual(added2, 0)

            # Reload from disk and verify retrieval
            mem2 = PlaybookMemory(path=pb_path)
            rules = mem2.retrieve_for_context("Pusha T - Diet Coke - YouTube - Google Chrome", "play song")
            self.assertEqual(len(rules), 2)
            self.assertTrue(any("Scroll down 600px" in r for r in rules))

    def test_decisions_model_escalation_rule(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        click_dec = Decision(action=ActionType.CLICK, target_label="Skip Ad", safety_tier=SafetyTier.SAFE)
        self.assertTrue(model.should_escalate_precision_aim(click_dec, ok=True, state_changed=False, already_retried=False))
        self.assertFalse(model.should_escalate_precision_aim(click_dec, ok=True, state_changed=True, already_retried=False))
        self.assertFalse(model.should_escalate_precision_aim(click_dec, ok=True, state_changed=False, already_retried=True))

        hotkey_dec = Decision(action=ActionType.HOTKEY, hotkey=["ctrl", "s"], safety_tier=SafetyTier.SAFE)
        self.assertFalse(model.should_escalate_precision_aim(hotkey_dec, ok=True, state_changed=False, already_retried=False))


if __name__ == "__main__":
    unittest.main()
