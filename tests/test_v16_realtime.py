"""Unit tests for v16 3-Tier Realtime Engine (gemini-decision-2 + 60 Hz MotorDaemon + Pipelined Loop)."""

from __future__ import annotations

import asyncio
import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from decision2_client import Decision2Client, Game3DDecision
from motor_controller import ContinuousMotorDaemon, MotorCommand
from realtime_loop import RealtimeAutonomousController, game3d_decision_to_motor


class _FakeSender:
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.rel_moves: list[tuple[int, int]] = []

    def press_key(self, k: str) -> None:
        self.events.append(("down", k))

    def release_key(self, k: str) -> None:
        self.events.append(("up", k))

    def move_mouse_relative(self, dx: int, dy: int) -> None:
        self.rel_moves.append((dx, dy))

    def set_mouse_button(self, btn: str, down: bool) -> None:
        self.events.append(("mouse", btn, down))

    def release_all(self) -> list[str]:
        self.events.append(("release_all",))
        return []


class TestV16RealtimeEngine(unittest.TestCase):
    def test_motor_daemon_diff_holds_relative_look_and_kill_switch(self) -> None:
        sender = _FakeSender()
        daemon = ContinuousMotorDaemon(sender=sender)
        daemon.start()
        try:
            # Tick 1: press W + smooth 180px relative camera turn + hold left to mine
            daemon.apply_command(
                MotorCommand(hold_keys={"w"}, look_dx=180, look_dy=-30, look_duration_ms=80, left_hold=True)
            )
            self.assertEqual(daemon.current_held_keys(), ["w"])
            # Tick 2: keep W held (must NOT press or release W again!) + add shift
            daemon.apply_command(MotorCommand(hold_keys={"w", "shift"}, left_hold=True))
            w_downs = [e for e in sender.events if e == ("down", "w")]
            w_ups = [e for e in sender.events if e == ("up", "w")]
            self.assertEqual(len(w_downs), 1)
            self.assertEqual(len(w_ups), 0)
            # Wait briefly for 60Hz loop to drain relative look steps
            import time
            time.sleep(0.12)
            daemon.emergency_stop()
            self.assertEqual(daemon.current_held_keys(), [])
            self.assertIn(("up", "w"), sender.events)
            self.assertIn(("mouse", "left", False), sender.events)
        finally:
            daemon.stop()

    def test_decision2_client_3d_schema_and_continuous_score_mapping(self) -> None:
        client = Decision2Client(api_key="test-key")
        captured_payloads = []

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "answers": {
                "move": {"type": "choice", "choice": "forward_sprint", "confidence": 0.92},
                "yaw_turn": {"type": "score", "score": 4.5, "confidence": 0.88},   # +90px right
                "pitch_look": {"type": "score", "score": 1.0, "confidence": 0.85}, # -35px up
                "jump": {"type": "noul", "noul": 0.81, "confidence": 0.81},
                "primary_action": {"type": "choice", "choice": "mine_hold", "confidence": 0.90},
                "hotbar": {"type": "choice", "choice": "slot_2", "confidence": 0.78},
                "stuck_or_danger": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                "subgoal_done": {"type": "noul", "noul": 0.02, "confidence": 0.98},
            },
            "usage": {"total_input_tokens": 520, "total_output_tokens": 0},
        }

        fake_http = MagicMock()
        def _fake_post(url, json=None):
            captured_payloads.append((url, json))
            return fake_resp
        fake_http.post.side_effect = _fake_post
        client._http = fake_http

        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (30, 120, 30)).save(buf, format="JPEG")
        dec = client.decide_3d_game_tick(buf.getvalue(), {"goal": "chop oak tree"})

        url, payload = captured_payloads[0]
        self.assertTrue(url.endswith("/v1beta/decisions"))
        self.assertEqual(payload["model"], "gemini-decision-2")
        self.assertEqual(len(payload["questions"]), 8)
        self.assertEqual(dec.move, "forward_sprint")
        self.assertEqual(dec.yaw_dx, 90)
        self.assertEqual(dec.pitch_dy, -35)
        self.assertTrue(dec.jump)
        self.assertEqual(dec.primary_action, "mine_hold")
        self.assertEqual(dec.hotbar, "slot_2")
        self.assertEqual(dec.input_tokens, 520)

        cmd = game3d_decision_to_motor(dec)
        self.assertEqual(cmd.hold_keys, {"w", "ctrl"})
        self.assertTrue(cmd.left_hold)
        self.assertIn("space", cmd.tap_keys)
        self.assertIn("2", cmd.tap_keys)

    def test_realtime_controller_async_loop_steer_and_completion(self) -> None:
        sender = _FakeSender()
        motor = ContinuousMotorDaemon(sender=sender)
        d2 = MagicMock(spec=Decision2Client)
        d2.recommended_cooldown_sec.return_value = 0.0
        ticks_returned = [
            Game3DDecision(move="forward", yaw_dx=60, jump=True, primary_action="mine_hold", subgoal_done_prob=0.1, latency_ms=135.0),
            Game3DDecision(move="stop", subgoal_done_prob=0.95, latency_ms=145.0),
        ]
        d2.decide_3d_game_tick.side_effect = ticks_returned

        ctrl = RealtimeAutonomousController(bridge=MagicMock(), decision2=d2, motor=motor)
        ctrl._fast_grab_frame = MagicMock(return_value=(b"\xff\xd8\xff\xd9", 0.05))

        async def _run():
            res = ctrl.start(goal="chop oak tree", mode="realtime_3d", max_minutes=1.0)
            self.assertEqual(res["status"], "AUTONOMOUS_STARTED")
            ctrl.steer("watch out for the cliff")
            await asyncio.sleep(0.25)
            self.assertGreaterEqual(ctrl.memory.ticks, 2)
            self.assertIn("watch out for the cliff", list(ctrl.memory.steering_hints))
            ctrl.stop("done")

        asyncio.run(_run())
        self.assertEqual(motor.current_held_keys(), [])

    def test_v16_tools_declared_in_live_agent(self) -> None:
        src = Path("live_agent.py").read_text(encoding="utf-8")
        for tool_name in ("start_autonomous_mode", "steer_autonomous_mode", "stop_autonomous_mode"):
            self.assertIn(f'name="{tool_name}"', src)

    def test_online_reward_critic_tracks_hits_misses_and_oscillation(self) -> None:
        from realtime_loop import OnlineRewardCritic

        critic = OnlineRewardCritic()
        # 1. Good forward motion + register a click
        r1 = critic.evaluate_tick(
            motion=0.09,
            center_diff=0.09,
            held_keys=["w"],
            next_dec=Game3DDecision(move="stop", yaw_dx=120, primary_action="attack_tap"),
        )
        self.assertGreater(r1, 0.0)
        # 2. Next tick: center_diff is tiny -> click whiffed, plus yaw ping-pong (-120)
        r2 = critic.evaluate_tick(
            motion=0.004,
            center_diff=0.005,
            held_keys=["w"],
            next_dec=Game3DDecision(move="stop", yaw_dx=-120, primary_action="place_right_click"),
        )
        self.assertLess(r2, 0.0)
        self.assertEqual(list(critic.click_outcomes), [False])
        self.assertEqual(critic.oscillation_count, 1)
        # 3. Next tick: center_diff >= 0.028 -> place hit!
        r3 = critic.evaluate_tick(
            motion=0.04,
            center_diff=0.06,
            held_keys=[],
            next_dec=Game3DDecision(move="forward", yaw_dx=0, primary_action="idle"),
        )
        self.assertGreater(r3, 0.5)
        self.assertEqual(list(critic.click_outcomes), [False, True])
        self.assertIn("clicks=1/2 hit", critic.summary())

    def test_manager_tactical_mode_and_hotbar_switch(self) -> None:
        from realtime_loop import StrategicManagerUpdate

        sender = _FakeSender()
        motor = ContinuousMotorDaemon(sender=sender)
        d2 = MagicMock(spec=Decision2Client)
        ctrl = RealtimeAutonomousController(bridge=MagicMock(), decision2=d2, motor=motor, manager_api_key="k")
        ctrl._query_manager_sync = MagicMock(
            return_value=StrategicManagerUpdate(
                observed_state="Standing on grass clearing",
                next_subgoal="Build wooden plank wall",
                steering_hint="Stop and place planks",
                tactical_mode="build",
                desired_hotbar_slot=3,
            )
        )
        asyncio.run(ctrl._run_manager_cycle(b"\xff\xd8\xff\xd9"))
        self.assertEqual(ctrl.memory.tactical_mode, "build")
        self.assertEqual(ctrl.memory.active_hotbar_slot, 3)
        self.assertIn("hotbar_slot(3)", list(ctrl.memory.recent_actions))
        self.assertTrue(any(ev == ("down", "3") for ev in sender.events))


if __name__ == "__main__":
    unittest.main()
