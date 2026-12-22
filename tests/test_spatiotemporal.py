"""Unit tests for spatiotemporal.py (TemporalClock, SpatialStateEstimator, 3D dead-reckoning & landmarks)."""

import math
import unittest

from spatiotemporal import SpatialStateEstimator, SpatioTemporalContext, TemporalClock


class TestSpatioTemporalAwareness(unittest.TestCase):
    def test_temporal_clock_tracks_dt_pauses_unchanged_and_budget(self) -> None:
        clk = TemporalClock(budget_sec=60.0, pause_threshold_sec=4.0)
        clk.reset(budget_sec=60.0, now=100.0)

        dt1 = clk.tick(state_changed=True, now=100.5)
        self.assertAlmostEqual(dt1, 0.5, places=3)
        self.assertFalse(clk.after_long_pause)
        self.assertAlmostEqual(clk.unchanged_sec(now=100.5), 0.0, places=3)

        # Simulate a 15-second 429 cooldown pause with no screen change
        dt2 = clk.tick(state_changed=False, now=115.5)
        self.assertAlmostEqual(dt2, 15.0, places=3)
        self.assertTrue(clk.after_long_pause)
        self.assertAlmostEqual(clk.unchanged_sec(now=115.5), 15.0, places=3)

        snap = clk.to_compact_dict(now=115.5, include_wall_clock=True)
        self.assertEqual(snap["elapsed_s"], 15.5)
        self.assertEqual(snap["budget_left_s"], 44.5)
        self.assertTrue(snap["after_pause"])
        self.assertIn("local_time", snap)
        self.assertIn("weekday", snap)

    def test_3d_motion_gated_dead_reckoning_and_relative_landmarks(self) -> None:
        sp = SpatialStateEstimator(px_per_deg_yaw=4.0, base_move_speed=4.0)

        # 1. Walk forward (North, yaw=0) for 1.0s with real visual motion -> moves +Y
        sp.integrate_3d_step(held_keys=["w"], yaw_dx=0, dt_sec=1.0, visual_motion=0.09)
        self.assertGreater(sp.y, 3.5)
        self.assertAlmostEqual(sp.x, 0.0, places=2)

        # Record a landmark ahead ("hilltop_clearing")
        sp.record_landmark("hilltop_clearing", kind="landmark", distance_est=4.0, rel_yaw_deg=0.0)

        # 2. Push into a solid wall (visual_motion=0.003 < 0.012) -> must NOT drift forward!
        y_before = sp.y
        sp.integrate_3d_step(held_keys=["w"], yaw_dx=0, dt_sec=1.0, visual_motion=0.003)
        self.assertAlmostEqual(sp.y, y_before, places=4)

        # 3. Turn 90 deg right (+360px at 4px/deg -> East) -> hilltop_clearing is now to our LEFT (-90 deg)!
        sp.integrate_3d_step(held_keys=[], yaw_dx=360, dt_sec=0.25, visual_motion=0.05)
        self.assertAlmostEqual(sp.yaw_deg, 90.0, places=1)
        bearings = sp.relative_bearings(limit=4)
        joined = " | ".join(bearings)
        self.assertIn("hilltop_clearing[landmark]", joined)
        self.assertIn("left (-90deg)", joined)
        self.assertIn("origin[origin]", joined)

    def test_2d_viewport_topology_and_telemetry_fusion(self) -> None:
        ctx = SpatioTemporalContext()
        ctx.space.update_2d(window_wh=(1920, 1080), cursor_xy_norm=(865, 750), scroll_delta=-360, changed_quadrant="bottom-right")
        d2 = ctx.to_prompt_dict(mode="2d")
        self.assertEqual(d2["space"]["scroll_depth"], 3)
        self.assertEqual(d2["space"]["last_diff_quadrant"], "bottom-right")

        # Fuse exact drone/sim telemetry
        ctx.space.fuse_telemetry({"x": 12.5, "y": -4.0, "z": 3.2, "yaw": math.pi / 2.0, "v_x": 1.5, "v_y": 0.0})
        d3 = ctx.to_prompt_dict(mode="3d")
        self.assertTrue(d3["space"]["grounded"])
        self.assertEqual(d3["space"]["pos"], [12.5, -4.0, 3.2])
        self.assertIn("E(+90deg)", d3["space"]["heading"])


if __name__ == "__main__":
    unittest.main()
