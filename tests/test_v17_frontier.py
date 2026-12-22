"""Unit tests for v17 frontier upgrades (Python worker, Decision 2 verifier/router/reranker, Best-of-N grounder, eval suite)."""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from decision2_client import Decision2Client
from eval_runner import run_eval_suite
from programmatic_tools import classify_python_script, run_python_script
from schemas import SafetyTier
from visual_grounder import BestOfNVisualGrounder, RollingStateCompactor, render_candidate_boxes_jpeg


class TestV17Frontier(unittest.TestCase):
    def test_python_worker_safety_and_execution(self) -> None:
        self.assertEqual(classify_python_script("import math\nprint(math.factorial(5))")[0], SafetyTier.SAFE)
        self.assertEqual(classify_python_script("open('a.txt', 'w').write('hi')")[0], SafetyTier.CONFIRM)
        self.assertEqual(classify_python_script("import ctypes\nprint(1)")[0], SafetyTier.BLOCK)
        self.assertEqual(classify_python_script("import requests\nrequests.get('http://x')")[0], SafetyTier.BLOCK)
        self.assertEqual(classify_python_script("print(open('.env').read())")[0], SafetyTier.BLOCK)

        ok, out = run_python_script("print(sum(range(1, 11)))")
        self.assertTrue(ok)
        self.assertEqual(out.strip(), "55")

    def test_decision2_verify_mark_done_and_rerank_candidates(self) -> None:
        d2 = Decision2Client(api_key="test")
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (20, 20, 20)).save(buf, format="JPEG")
        jpg = buf.getvalue()

        # Case 1: mark_done rejected when P(done)=0.22
        fake_http = MagicMock()
        r1 = MagicMock(status_code=200)
        r1.json.return_value = {
            "answers": {
                "goal_visually_complete": {"type": "noul", "noul": 0.22, "confidence": 0.78},
                "evidence_strength": {"type": "score", "score": 0.8, "confidence": 0.80},
            },
            "usage": {"total_input_tokens": 300, "total_output_tokens": 0},
        }
        fake_http.post.return_value = r1
        d2._http = fake_http
        approved, prob, ev, _ = d2.verify_mark_done(jpg, "Draw square", "Done", [])
        self.assertFalse(approved)
        self.assertAlmostEqual(prob, 0.22)

        # Case 2: rerank_visual_candidates picks box [2]
        r2 = MagicMock(status_code=200)
        r2.json.return_value = {
            "answers": {"best_box": {"type": "choice", "choice": "cand_2", "confidence": 0.91}},
            "usage": {"total_input_tokens": 350, "total_output_tokens": 0},
        }
        fake_http.post.return_value = r2
        idx, conf, _ = d2.rerank_visual_candidates(jpg, "Gear Icon", "Open settings", num_candidates=3)
        self.assertEqual(idx, 2)
        self.assertAlmostEqual(conf, 0.91)

    def test_best_of_n_visual_grounder_end_to_end(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (160, 90), (50, 50, 50)).save(buf, format="JPEG")
        jpg = buf.getvalue()

        sys2 = MagicMock()
        sys2.propose_target_candidates.return_value = [(200, 300), (510, 420), (800, 120)]
        d2 = MagicMock()
        d2.rerank_visual_candidates.return_value = (2, 0.94, 140.0)

        grounder = BestOfNVisualGrounder(system2=sys2, decision2=d2)
        res = grounder.locate_verified_target(jpg, "Gear Icon", "Open settings", "Chrome")
        self.assertIsNotNone(res)
        self.assertEqual((res[0], res[1]), (510, 420))
        self.assertIn("best_of_3_verified(#2", res[2])

    def test_eval_runner_15_of_15_passes(self) -> None:
        rep = run_eval_suite(save_report=False)
        self.assertEqual(rep["passed"], 15)
        self.assertEqual(rep["total"], 15)
        self.assertEqual(rep["pass_rate_pct"], 100.0)

    def test_v17_wired_in_live_agent(self) -> None:
        src = Path("live_agent.py").read_text(encoding="utf-8")
        self.assertIn('name="run_python_script"', src)
        self.assertIn("MARK_DONE_REJECTED", src)
        self.assertIn("BestOfNVisualGrounder", src)
        self.assertIn("world_state_digest", src)



    def test_windows_agent_arena_adapter_and_scorecard(self) -> None:
        import tempfile
        from telemetry_and_notes import SixClockTelemetry, summarize_latest_telemetry_log
        from windows_agent_arena_adapter import WindowsAgentArenaAdapter, parse_a11y_candidates
        from decision2_client import DesktopReflexDecision

        xml = (
            '<Window name="Notepad">'
            '<Button name="Save" BoundingRectangle="100,40,180,70" />'
            '<Edit name="Editor" BoundingRectangle="10,80,800,600" />'
            '</Window>'
        )
        cands, centers = parse_a11y_candidates(xml)
        self.assertEqual(len(cands), 2)
        self.assertEqual(centers["el_1"], (140, 55))

        adapter = WindowsAgentArenaAdapter(api_key="")
        adapter.decision2 = MagicMock()
        adapter.decision2.decide_desktop_tick.return_value = DesktopReflexDecision(
            target_key="el_1", action_kind="click", is_safe=True, goal_done_prob=0.1, confidence=0.92, latency_ms=130.0
        )
        rationale, actions = adapter.predict("Save the document", {"screenshot": b"\xff\xd8\xff\xd9", "accessibility_tree": xml})
        self.assertEqual(actions, ["pyautogui.click(140, 55)"])

        adapter.decision2.decide_desktop_tick.return_value = DesktopReflexDecision(
            target_key="other", action_kind="wait", is_safe=True, goal_done_prob=0.95, confidence=0.95, latency_ms=120.0
        )
        _, done_actions = adapter.predict("Save the document", {"screenshot": b"\xff\xd8\xff\xd9", "accessibility_tree": xml})
        self.assertEqual(done_actions, ["DONE"])

        with tempfile.TemporaryDirectory() as td:
            tel = SixClockTelemetry(log_dir=td)
            tel.record("click", "Save", "EXECUTED", observation_ms=15, dispatch_ms=40, app_response_ms=80)
            tel.record("hotkey", "ctrl+s", "NO_EFFECT", observation_ms=0, dispatch_ms=20, app_response_ms=90)
            rep = summarize_latest_telemetry_log(td)
            self.assertIn("Steps: 2", rep)
            self.assertIn("EXECUTED: 1 (50.0%)", rep)


if __name__ == "__main__":
    unittest.main()
