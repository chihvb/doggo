"""Unit tests for PlanManager, ActionQueue, pre-action verification, ActionDeduplicator, and toast length guard."""

from __future__ import annotations

import unittest

from decisions_model import HybridDecisionsModel
from plan_manager import ActionDeduplicator, PlanManager
from schemas import (
    ActionType,
    BoundingBox,
    LiveObservation,
    ScreenSnapshot,
    UIElement,
)


class TestPlanManagerAndDeduplicator(unittest.TestCase):
    def test_create_modify_skip_pause_cancel_plan(self) -> None:
        pm = PlanManager()
        plan = pm.create_plan(
            goal="Bulk delete rows",
            raw_steps=[
                {"title": "Click delete icon", "target_label": "حذف ملف الطفل"},
                {"title": "Confirm modal", "target_label": "نعم، تأكيد الحذف النهائي"},
                {"title": "Export summary"},
            ],
        )
        self.assertEqual(len(plan.steps), 3)
        self.assertEqual(pm.current_step().step_id, 1)

        # Verify step 1 against live screen
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Admin - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h1",
            elements=[
                UIElement(
                    id=48,
                    name="حذف ملف الطفل",
                    control_type="Button",
                    bbox=BoundingBox(left=380, top=480, right=410, bottom=510),
                )
            ],
        )
        ver = pm.verify_step_against_snapshot(snap)
        self.assertTrue(ver["target_visible_now"])
        self.assertIn("[48]", ver["matched_control"])

        # Complete step 1, skip step 2, modify step 3
        pm.mark_current_step("completed")
        self.assertEqual(pm.current_step().step_id, 2)
        ok, _ = pm.update_plan("skip_step", step_id=2)
        self.assertTrue(ok)
        self.assertEqual(pm.current_step().step_id, 3)

        ok, _ = pm.update_plan("modify_step", step_id=3, new_title="Export PDF report")
        self.assertTrue(ok)
        self.assertEqual(pm.current_step().title, "Export PDF report")

        # Pause & resume
        pm.update_plan("pause")
        self.assertTrue(pm.plan.paused)
        pm.update_plan("resume")
        self.assertFalse(pm.plan.paused)

        # Queue & cancel clears queue
        self.assertEqual(pm.enqueue_actions([{"tool_name": "click_ui", "args": {"label": "Export"}}]), 1)
        pm.cancel_plan("User stopped")
        self.assertTrue(pm.plan.cancelled)
        self.assertEqual(len(pm.queue), 0)

    def test_action_deduplicator_blocks_identical_click_on_same_state(self) -> None:
        dedup = ActionDeduplicator(window_sec=3.0)
        dedup.record("click", "نعم، تأكيد الحذف النهائي", "hash_abc", now=100.0)
        # Same action, same dom_hash within window -> blocked
        reason = dedup.check_duplicate("click", "نعم، تأكيد الحذف النهائي", "hash_abc", now=101.2)
        self.assertIsNotNone(reason)
        # Same action, NEW dom_hash (screen updated!) -> allowed
        self.assertIsNone(dedup.check_duplicate("click", "نعم، تأكيد الحذف النهائي", "hash_new", now=101.2))
        # Same action after window expires -> allowed
        self.assertIsNone(dedup.check_duplicate("click", "نعم، تأكيد الحذف النهائي", "hash_abc", now=104.0))

    def test_toast_banner_does_not_match_short_delete_button(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="نادي غالاكسي الرياضي - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h_toast",
            elements=[
                UIElement(
                    id=18,
                    name="🗑️ تم حذف ملف الطفل بنجاح من قاعدة البيانات!",
                    control_type="Button",
                    bbox=BoundingBox(left=850, top=80, right=1120, bottom=120),
                )
            ],
        )
        obs = LiveObservation(
            screen_summary="Click delete row",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[48],
            target_description="حذف ملف الطفل",
            confidence=0.90,
        )
        decision = model.decide("Delete rows", snap, obs, [])
        self.assertEqual(decision.action, ActionType.WAIT)
        self.assertIsNone(decision.target_element_id)


if __name__ == "__main__":
    unittest.main()
