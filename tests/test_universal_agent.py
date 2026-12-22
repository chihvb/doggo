"""Phase 5: In-Vitro Generalization Benchmarks (Unseen Drone Physics Sim, Long-Horizon E-Commerce Store,
Cognitive Priors, Universal Circuit Breaker, and MCP Mission Planning).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock

from cognitive_priors import (
    REGIME_CONTINUOUS_CONTROL,
    REGIME_DISCRETE_UI,
    REGIME_SPATIAL_CANVAS,
    REGIME_SYMBOLIC,
    bootstrap_in_vitro_competence,
    classify_regime,
    format_regime_brief,
)
from control_kernel import (
    ActiveSystemIDProbe,
    ContinuousControlKernel,
    Win32MotorActuatorAdapter,
)
from episodic_memory import EpisodicMemoryStore
from general_critic import UniversalCircuitBreaker
from horizon_kernel import (
    HorizonKernel,
    MissionBlackboard,
    MissionNode,
    NodeExecutionResult,
    PlannedNodeSpec,
    ResilientPlannerBackend,
    detect_human_boundary,
)
from skill_synthesizer import SkillSynthesizer


class _UnseenRandomizedDroneSim:
    """Offline 4-DOF quadcopter physics simulator with shuffled channels & inverted axes.

    The agent has ZERO prior knowledge of which channel maps to x/y/z/yaw, what the
    axis polarities (+1/-1) are, or what the thrust gains are.
    """

    def __init__(self) -> None:
        self.pos = {"x": 0.0, "y": 0.0, "z": 1.0, "yaw": 0.0}
        self.vel = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}
        # Deliberately scrambled channel -> (state_axis, polarity, gain)
        self._secret_map = {
            "ch_a": ("z", -1.0, 2.2),    # Inverted vertical throttle
            "ch_b": ("x", -1.0, 1.8),    # Inverted forward/back pitch
            "ch_c": ("yaw", -1.0, 2.5),  # Inverted yaw
            "ch_d": ("y", +1.0, 1.6),    # Normal lateral roll
        }
        self.last_cmd: Dict[str, float] = {k: 0.0 for k in self._secret_map}
        self.neutral_calls = 0
        self.dt = 0.05
        self.drag = 0.25

    @property
    def input_channels(self) -> List[str]:
        return list(self._secret_map.keys())

    def read_state(self) -> Dict[str, float]:
        return {
            "x": self.pos["x"],
            "y": self.pos["y"],
            "z": self.pos["z"],
            "yaw": self.pos["yaw"],
            "v_x": self.vel["x"],
            "v_y": self.vel["y"],
            "v_z": self.vel["z"],
            "v_yaw": self.vel["yaw"],
        }

    def apply_control(self, commands: Dict[str, float]) -> None:
        self.last_cmd = {k: max(-1.0, min(1.0, float(commands.get(k, 0.0)))) for k in self._secret_map}

    def neutral(self) -> None:
        self.neutral_calls += 1
        self.last_cmd = {k: 0.0 for k in self._secret_map}

    def step_physics(self) -> None:
        for ch, (ax, pol, gain) in self._secret_map.items():
            accel = pol * gain * self.last_cmd.get(ch, 0.0) - self.drag * self.vel[ax]
            self.vel[ax] += accel * self.dt
            self.pos[ax] += self.vel[ax] * self.dt


class TestUniversalGeneralizableAgent(unittest.TestCase):
    def test_in_vitro_bootstrap_idempotent_and_regime_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = EpisodicMemoryStore(db_path=str(Path(td) / "ep.db"))
            synth = SkillSynthesizer(path=str(Path(td) / "skills.json"))

            r1, s1 = bootstrap_in_vitro_competence(memory_store=mem, skill_synth=synth)
            self.assertGreaterEqual(r1, 20)
            self.assertGreaterEqual(s1, 4)

            # Second bootstrap must be 100% idempotent
            r2, s2 = bootstrap_in_vitro_competence(memory_store=mem, skill_synth=synth)
            self.assertEqual((r2, s2), (0, 0))

            self.assertEqual(classify_regime("Pilot the quadcopter drone to waypoint A"), REGIME_CONTINUOUS_CONTROL)
            self.assertEqual(classify_regime("Open an e-commerce store on NovaShop and publish products"), REGIME_DISCRETE_UI)
            self.assertEqual(classify_regime("Draw an architectural floorplan diagram on canvas"), REGIME_SPATIAL_CANVAS)
            self.assertEqual(classify_regime("Generate a CSV report with Python script"), REGIME_SYMBOLIC)

            brief = format_regime_brief(REGIME_CONTINUOUS_CONTROL, goal="fly drone", memory_store=mem)
            self.assertIn("ACTIVE_REGIME: continuous_control", brief)
            self.assertIn("ACTIVE SYSTEM IDENTIFICATION", brief)
            self.assertIn("DEADMAN NEUTRAL FAILSAFE", brief)

    def test_zero_shot_unseen_drone_system_id_waypoints_and_deadman(self) -> None:
        sim = _UnseenRandomizedDroneSim()
        probe = ActiveSystemIDProbe(probe_amplitude=0.18, probe_ticks=2, settle_ticks=2)

        # 1. Zero-shot empirical discovery of scrambled & inverted axes
        jac = probe.identify(sim, ["x", "y", "z", "yaw"], app_key="unseen_drone_sim", step_fn=sim.step_physics)
        self.assertEqual(jac.probes_run, 4)
        self.assertEqual(jac.axis_maps["z"].channel, "ch_a")
        self.assertEqual(jac.axis_maps["z"].polarity, -1.0)
        self.assertEqual(jac.axis_maps["x"].channel, "ch_b")
        self.assertEqual(jac.axis_maps["x"].polarity, -1.0)
        self.assertEqual(jac.axis_maps["yaw"].channel, "ch_c")
        self.assertEqual(jac.axis_maps["yaw"].polarity, -1.0)
        self.assertEqual(jac.axis_maps["y"].channel, "ch_d")
        self.assertEqual(jac.axis_maps["y"].polarity, 1.0)

        # Drone stayed safely near initial hover during reversible micro-probing
        self.assertLess(abs(sim.pos["x"]), 0.25)
        self.assertLess(abs(sim.pos["y"]), 0.25)
        self.assertLess(abs(sim.pos["z"] - 1.0), 0.25)

        # 2. Fly cleanly through 3 sequential 3D waypoints with PD damping + slew limiter
        ctrl = ContinuousControlKernel(
            adapter=sim,
            jacobian=jac,
            kp=2.2,
            kd=1.8,
            max_slew=0.30,
            deadman_sec=0.80,
        )
        waypoints = [
            {"x": 2.5, "y": -1.5, "z": 3.0, "yaw": 0.8},
            {"x": -1.0, "y": 2.0, "z": 2.0, "yaw": -0.6},
            {"x": 0.0, "y": 0.0, "z": 1.2, "yaw": 0.0},
        ]
        t_sim = 100.0
        for wp in waypoints:
            reached = False
            for _ in range(220):
                t_sim += sim.dt
                ctrl.set_target(wp, mode="track", now=t_sim)
                _, err = ctrl.step(dt=sim.dt, now=t_sim)
                sim.step_physics()
                if err < 0.12:
                    reached = True
                    break
            self.assertTrue(reached, f"Drone failed to converge to waypoint {wp} (final pos={sim.pos})")

        # 3. Deadman-neutral failsafe triggers immediately on stale setpoint / VLM stall
        prev_neutrals = sim.neutral_calls
        cmds, _ = ctrl.step(dt=sim.dt, now=t_sim + 1.5)
        self.assertTrue(ctrl.deadman_tripped)
        self.assertGreater(sim.neutral_calls, prev_neutrals)
        self.assertTrue(all(v == 0.0 for v in cmds.values()))

    def test_long_horizon_ecommerce_store_pause_decompose_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = str(Path(td) / "ep.db")
            missions_dir = str(Path(td) / "missions")
            mem = EpisodicMemoryStore(db_path=db_path)

            def _granular_decomposer(goal: str, ctx: str, bb: MissionBlackboard) -> List[PlannedNodeSpec]:
                if "upload catalog" in goal.lower() or "configure store" in goal.lower():
                    return [
                        PlannedNodeSpec(title="Upload product CSV batch via DOM form", regime=REGIME_DISCRETE_UI),
                        PlannedNodeSpec(title="Configure shipping rates and store theme", regime=REGIME_DISCRETE_UI),
                    ]
                return []

            planner = ResilientPlannerBackend(api_key="", custom_decomposer=_granular_decomposer)
            hk = HorizonKernel(missions_dir=missions_dir, memory_store=mem, planner=planner, allow_remote_planner=False)

            goal = "Open an e-commerce store on NovaShop, create 3 products, configure shipping, and verify storefront"
            mission = hk.create_mission(goal=goal, app_key="novashop.example", initial_facts={"store_name": "Atlas Gear"})
            self.assertEqual(len(mission.root_nodes), 4)
            self.assertEqual(mission.root_nodes[1].regime, REGIME_SYMBOLIC)

            state = {"authed": False, "upload_split_triggered": False, "products_uploaded": False}

            def _exec_symbolic(node: MissionNode, bb: MissionBlackboard, brief: str) -> NodeExecutionResult:
                self.assertIn("PREPARE OFFLINE FIRST", brief)
                csv_path = Path(td) / "atlas_catalog.csv"
                csv_path.write_text("title,price\nBackpack,79\nBottle,24\nLamp,39\n", encoding="utf-8")
                return NodeExecutionResult(
                    status="done",
                    note="Generated and validated 3-product CSV offline",
                    blackboard_updates={"catalog_count": 3, "catalog_csv": str(csv_path)},
                    artifacts=[str(csv_path)],
                )

            def _exec_ui(node: MissionNode, bb: MissionBlackboard, brief: str) -> NodeExecutionResult:
                t_low = node.title.lower()
                if "account/dashboard" in t_low:
                    if not state["authed"]:
                        return NodeExecutionResult(
                            status="retry",
                            note="Screen shows: Please enter your two-factor verification code (2FA) to continue.",
                        )
                    return NodeExecutionResult(
                        status="done",
                        note="Authenticated admin dashboard open",
                        blackboard_updates={"admin_url": "https://novashop.example/admin"},
                    )
                if "configure store settings" in t_low and not state["upload_split_triggered"]:
                    state["upload_split_triggered"] = True
                    return NodeExecutionResult(
                        status="needs_decompose",
                        note="Multi-tab form too large for single step; split into catalog upload + shipping/theme.",
                    )
                if "upload product csv" in t_low:
                    self.assertEqual(bb.facts.get("catalog_count"), 3)
                    state["products_uploaded"] = True
                    return NodeExecutionResult(
                        status="done",
                        note="Uploaded 3 products from validated CSV",
                        blackboard_updates={"uploaded_products": ["Backpack", "Bottle", "Lamp"]},
                    )
                if "shipping rates" in t_low:
                    return NodeExecutionResult(status="done", note="Shipping & theme saved")
                if "preview and checkout" in t_low:
                    self.assertTrue(state["products_uploaded"])
                    return NodeExecutionResult(
                        status="done",
                        note="Live storefront verified: 3 products visible & add-to-cart works",
                        artifacts=["https://atlas-gear.novashop.example"],
                    )
                return NodeExecutionResult(status="done", note="Completed UI step")

            executors = {REGIME_SYMBOLIC: _exec_symbolic, REGIME_DISCRETE_UI: _exec_ui}

            # Phase A: Runs until automatic 2FA human boundary pause
            paused = hk.run_mission(mission, executors=executors, max_node_runs=20)
            self.assertEqual(paused.status, "paused_human")
            self.assertEqual(paused.blackboard.human_handoff_reason, "2fa_otp")

            # Phase B: Simulate full process restart -> reload mission from disk & resume after user completes 2FA
            hk2 = HorizonKernel(missions_dir=missions_dir, memory_store=mem, planner=planner, allow_remote_planner=False)
            state["authed"] = True
            resumed = hk2.resume_mission(paused.mission_id, human_note="User completed 2FA login")
            self.assertIsNotNone(resumed)
            finished = hk2.run_mission(resumed, executors=executors, max_node_runs=30)

            self.assertEqual(finished.status, "completed")
            self.assertEqual(finished.blackboard.facts["store_name"], "Atlas Gear")
            self.assertEqual(finished.blackboard.facts["uploaded_products"], ["Backpack", "Bottle", "Lamp"])
            self.assertIn("https://atlas-gear.novashop.example", finished.blackboard.artifacts)
            self.assertEqual(finished.root_nodes[2].status, "decomposed")
            self.assertEqual(len(finished.root_nodes[2].children), 2)

            # Distilled mission episode persisted into EpisodicMemoryStore
            recalled = mem.recall(query="NovaShop e-commerce", app_key="novashop.example", limit=5)
            self.assertTrue(any("NovaShop" in r for r in recalled))

    def test_universal_circuit_breaker_and_human_boundary_detector(self) -> None:
        cb = UniversalCircuitBreaker(max_zero_diff_repeats=2)
        self.assertIsNone(cb.record("hover_expand", "minimap", succeeded=False))
        alert1 = cb.record("hover_expand", "minimap", succeeded=False)
        self.assertIsNotNone(alert1)
        self.assertIn("BREAKER_ZERO_DIFF", alert1)
        self.assertTrue(cb.is_locked("hover_expand", "minimap"))

        cb2 = UniversalCircuitBreaker()
        cb2.record("zoom_in", "map", succeeded=True)
        cb2.record("zoom_out", "map", succeeded=True)
        cb2.record("zoom_in", "map", succeeded=True)
        alert2 = cb2.record("zoom_out", "map", succeeded=True)
        self.assertIsNotNone(alert2)
        self.assertIn("BREAKER_OSCILLATION", alert2)
        self.assertTrue(cb2.is_locked("zoom_in", "map"))
        self.assertTrue(cb2.is_locked("zoom_out", "map"))

        self.assertEqual(detect_human_boundary("Cloudflare Turnstile: verify you are human"), "captcha")
        self.assertEqual(detect_human_boundary("Enter credit card number & CVV to pay"), "payment_checkout")
        self.assertIsNone(detect_human_boundary("Welcome to dashboard settings"))

    def test_win32_actuator_adapter_and_mcp_plan_mission(self) -> None:
        fake_motor = MagicMock()
        adapter = Win32MotorActuatorAdapter(motor=fake_motor)
        adapter.apply_control({"forward": 0.6, "strafe": -0.5, "yaw": 0.5, "pitch": -0.25})
        fake_motor.apply_command.assert_called_once()
        cmd = fake_motor.apply_command.call_args[0][0]
        self.assertEqual(cmd.hold_keys, {"w", "a"})
        self.assertEqual(cmd.look_dx, 120)
        self.assertEqual(cmd.look_dy, -30)
        adapter.neutral()
        fake_motor.emergency_stop.assert_called_once()

        from mcp_server import DesktopMCPServer

        srv = DesktopMCPServer(bridge=MagicMock(), decisions=MagicMock())
        srv._api_key = ""
        resp = srv.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "desktop_plan_mission",
                    "arguments": {"op": "create", "goal": "Launch a demo store and verify catalog"},
                },
            }
        )
        self.assertIn("result", resp)
        text = resp["result"]["content"][0]["text"]
        self.assertIn("MISSION_CREATED", text)
        self.assertIn("mission_", text)


if __name__ == "__main__":
    unittest.main()
