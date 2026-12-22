"""Unit tests for v18 Self-Teaching Adaptive Interface Discovery, Skill Synthesis, Bezier/Middle-Mouse Controls, and Multi-Monitor."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from decision2_client import Decision2Client
from interface_mapper import (
    InterfaceMapper,
    from_window_relative,
    normalize_app_key,
    to_window_relative,
)
from motor_controller import ContinuousMotorDaemon, MotorCommand, interpolate_bezier_path
from schemas import BoundingBox, ScreenSnapshot, UIElement
from skill_synthesizer import SkillSynthesizer
from win_bridge import WindowsBridge


class TestV18Adaptive(unittest.TestCase):
    def test_window_relative_coordinates_survive_resize_and_move(self) -> None:
        win1 = (100, 50, 1100, 650)  # 1000x600 window
        wx, wy = to_window_relative(350, 200, win1)  # 25% across, 25% down
        self.assertEqual((wx, wy), (250, 250))
        # Move window to second monitor and resize to 2000x1000
        win2 = (1920, 0, 3920, 1000)
        px, py = from_window_relative(wx, wy, win2)
        self.assertEqual((px, py), (2420, 250))

    def test_interface_mapper_passive_and_active_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mapper = InterfaceMapper(profiles_dir=td)
            snap = ScreenSnapshot(
                timestamp=1.0,
                window_title="Scene.blend - Blender",
                width=1920,
                height=1080,
                dom_hash="bl1",
                elements=[
                    UIElement(id=1, name="Undo (Ctrl+Z)", control_type="Button", bbox=BoundingBox(left=20, top=40, right=100, bottom=70)),
                    UIElement(id=2, name="Rotate (R)", control_type="Button", bbox=BoundingBox(left=20, top=90, right=100, bottom=120)),
                ],
            )
            prof = mapper.passive_discover(snap, win_rect=(0, 0, 1920, 1080))
            self.assertEqual(prof.app_key, "blender")
            self.assertEqual(prof.app_kind, "3d_viewport_orbit")
            self.assertEqual(prof.discovered_hotkeys.get("undo"), "ctrl+z")
            self.assertEqual(prof.discovered_hotkeys.get("rotate"), "r")
            self.assertIn("orbit_left", prof.custom_actions)

            # Reload from disk
            mapper2 = InterfaceMapper(profiles_dir=td)
            reloaded = mapper2.load_profile("blender")
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded.discovered_hotkeys.get("rotate"), "r")

            # Active micro-probe detects scroll zoom cleanly
            fake_bridge = MagicMock()
            fake_bridge.execute_modifier_scroll.return_value = (True, "ok")
            fake_bridge.wait_for_change.return_value = (True, 60.0)
            prof_p, findings = mapper.active_micro_probe(fake_bridge, snap)
            self.assertEqual(prof_p.motion_bindings.get("zoom"), "scroll")
            self.assertTrue(len(findings) >= 1)

    def test_skill_synthesizer_action_python_safety_and_decision2_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            syn = SkillSynthesizer(path=str(Path(td) / "skills.json"))
            ok, _, sk = syn.register_action_skill(
                name="Quick Search",
                description="Focus address bar and search a query",
                steps=[{"action": "hotkey", "keys": ["ctrl", "l"]}, {"action": "type", "text": "{{query}}", "press_enter": True}],
                app_key="chrome",
            )
            self.assertTrue(ok)
            self.assertEqual(sk.parameters, ["query"])
            inst = syn.instantiate(sk, {"query": "algeria flag"})
            self.assertEqual(inst.steps[1]["text"], "algeria flag")

            # Safe Python skill accepted, unsafe blocked
            ok_py, _, _ = syn.register_python_skill("Sum Numbers", "Sum numbers", "print(sum([1, 2, {{n}}]))")
            self.assertTrue(ok_py)
            ok_bad, msg_bad, _ = syn.register_python_skill("Bad", "Unsafe", "import subprocess; subprocess.run(['ls'])")
            self.assertFalse(ok_bad)
            self.assertIn("Refused unsafe", msg_bad)

            # Decision 2 150ms skill selection
            d2 = MagicMock()
            d2.select_learned_skill.return_value = ("quick_search", 0.93, 130.0)
            matched, conf = syn.match_skill("search for cats", app_key="chrome", decision2=d2, jpeg_bytes=b"\xff\xd8")
            self.assertIsNotNone(matched)
            self.assertEqual(matched.skill_id, "quick_search")
            self.assertGreater(conf, 0.9)

    def test_bezier_interpolation_middle_button_and_multimonitor(self) -> None:
        pts = interpolate_bezier_path([(0, 0), (100, 200), (200, 0)], steps=20)
        self.assertEqual(pts[0], (0, 0))
        self.assertEqual(pts[-1], (200, 0))
        self.assertEqual(pts[10], (100, 100))  # exact midpoint of quadratic Bezier

        events = []
        class _S:
            def press_key(self, k): events.append(("down", k))
            def release_key(self, k): events.append(("up", k))
            def move_mouse_relative(self, dx, dy): events.append(("rel", dx, dy))
            def set_mouse_button(self, b, d): events.append(("btn", b, d))
            def release_all(self): return []
        daemon = ContinuousMotorDaemon(sender=_S())
        daemon.apply_command(MotorCommand(middle_hold=True))
        self.assertIn(("btn", "middle", True), events)
        daemon.emergency_stop()
        self.assertIn(("btn", "middle", False), events)

        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge._mss_mod = None
        bridge.monitor_index = 1
        bridge.dry_run = True
        bridge.execution_mode = "drive"
        mons = bridge.list_monitors()
        self.assertEqual(len(mons), 1)
        ok_b, msg_b = bridge.execute_bezier_drag([(10, 10), (50, 80), (100, 10)], button="middle", modifiers=["shift"])
        self.assertTrue(ok_b)
        self.assertIn("middle-drag", msg_b)

    def test_decision2_dynamic_profile_tick(self) -> None:
        d2 = Decision2Client(api_key="test")
        fake_http = MagicMock()
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "answers": {
                "action": {"type": "choice", "choice": "orbit_right", "confidence": 0.91},
                "pan_x": {"type": "score", "score": 5.0, "confidence": 0.86},
                "pan_y": {"type": "score", "score": 2.0, "confidence": 0.90},
                "goal_done": {"type": "noul", "noul": 0.04, "confidence": 0.96},
                "hotkey_pick": {"type": "choice", "choice": "none", "confidence": 0.92},
            },
            "usage": {"total_input_tokens": 410, "total_output_tokens": 0},
        }
        fake_http.post.return_value = resp
        d2._http = fake_http

        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (10, 10, 10)).save(buf, format="JPEG")
        act, hk, dx, dy, done_p, conf, _ = d2.decide_dynamic_profile_tick(
            buf.getvalue(), {"goal": "orbit cube"}, {"orbit_left": "left", "orbit_right": "right", "idle": "idle"}, {"rotate": "r"}
        )
        self.assertEqual(act, "orbit_right")
        self.assertEqual(dx, 120)
        self.assertEqual(dy, 0)
        self.assertEqual(hk, "none")

    def test_v18_tools_declared_in_live_agent(self) -> None:
        src = Path("live_agent.py").read_text(encoding="utf-8")
        for tool in ("discover_interface", "save_learned_skill", "run_learned_skill", "bezier_drag_mouse", "modifier_scroll", "switch_monitor"):
            self.assertIn(f'name="{tool}"', src)


if __name__ == "__main__":
    unittest.main()
