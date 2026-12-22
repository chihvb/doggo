"""Unit tests for general_critic (ActionOutcome, ControlPhysics, PhaseBudgetTracker)."""

import unittest
from general_critic import ActionOutcome, ControlPhysics, PhaseBudgetTracker


class TestGeneralCritic(unittest.TestCase):
    def test_control_physics_adapts_hold_to_tap_on_repeated_whiffs(self) -> None:
        phys = ControlPhysics(app_key="classic.minecraft.net", click_mode="hold")
        self.assertIsNone(phys.record_click_outcome("mine_hold", hit=False))
        msg = phys.record_click_outcome("mine_hold", hit=False)
        self.assertIsNotNone(msg)
        self.assertEqual(phys.click_mode, "tap")

    def test_phase_budget_tracker_forces_pivot_after_stale_cycles(self) -> None:
        tr = PhaseBudgetTracker(current_phase="navigate", max_stale_cycles=2)
        self.assertIsNone(tr.advance_cycle(new_phase="navigate", progress_delta=0))
        pivot = tr.advance_cycle(new_phase="navigate", progress_delta=0)
        self.assertIsNotNone(pivot)
        self.assertIn("FORCE_PIVOT", pivot)
        # Switching phase resets stale counter
        self.assertIsNone(tr.advance_cycle(new_phase="build", progress_delta=0))
        self.assertEqual(tr.current_phase, "build")
        self.assertEqual(tr.cycles_in_phase, 1)

    def test_action_outcome_and_stale_streak(self) -> None:
        tr = PhaseBudgetTracker()
        tr.record_outcome(ActionOutcome(action="click", channel="dom", succeeded=True, delta=0.12))
        tr.record_outcome(ActionOutcome(action="click", channel="dom", succeeded=False, delta=0.0))
        tr.record_outcome(ActionOutcome(action="click", channel="dom", succeeded=False, delta=0.0))
        self.assertEqual(tr.stale_streak(), 2)
        self.assertIn("recent_ok=1/3", tr.summary())

    def test_spatial_reasoned_target_requires_street_view_ready(self) -> None:
        from decision2_driver import SpatialReasonedTarget

        not_ready = SpatialReasonedTarget(guess_label="OpenGuessr, World", clues="Mode selector screen", is_street_view_ready=False)
        self.assertFalse(not_ready.is_street_view_ready)
        ready = SpatialReasonedTarget(
            guess_label="Vietnam, Binh Duong",
            clues="Dirt road with Duong text and rubber trees",
            is_street_view_ready=True,
        )
        self.assertTrue(ready.is_street_view_ready)


if __name__ == "__main__":
    unittest.main()
