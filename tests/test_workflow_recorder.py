"""Unit tests for Programming-by-Demonstration workflow recording, library persistence, and generalization."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from system2_learner import System2Advisor
from workflow_recorder import (
    GeneralizedStep,
    GeneralizedWorkflow,
    RecordedEvent,
    RecordedSession,
    WorkflowLibrary,
    WorkflowParameter,
    WorkflowRecorder,
)


class _DummyBridge:
    def get_monitor_rect(self):
        return {"left": 0, "top": 0, "width": 1920, "height": 1080}

    def inspect_point_label(self, x_px: int, y_px: int):
        return "Google Chrome", "Edit: Search"

    def capture_keyframe_jpeg(self, max_width: int = 960, quality: int = 68, marker_norm=None):
        return b"\xff\xd8\xff\xe0dummyjpeg", 960, 540


class TestWorkflowRecorderAndLibrary(unittest.TestCase):
    def test_library_save_reload_find_and_parameter_substitution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib_path = Path(td) / "workflows.json"
            lib = WorkflowLibrary(path=str(lib_path))

            wf = GeneralizedWorkflow(
                id="Search Google Images",
                name="Search Google Images",
                summary="Opens Chrome and searches Google Images for a given query.",
                parameters=[
                    WorkflowParameter(
                        name="search_query",
                        description="Topic to search for",
                        example_value="cats",
                    )
                ],
                steps=[
                    GeneralizedStep(
                        step_number=1,
                        intent="Focus Chrome and click the search box",
                        action_hint="click_ui",
                        target_app="Google Chrome",
                        target_control_hint="Edit: Search",
                        verification_check="Search box is focused",
                    ),
                    GeneralizedStep(
                        step_number=2,
                        intent="Type {{search_query}} and press Enter",
                        action_hint="type_text",
                        target_app="Google Chrome",
                        value_template="{{search_query}}",
                        verification_check="Image results for {{search_query}} load",
                    ),
                ],
                apps_used=["Google Chrome"],
                raw_events_count=4,
            )
            saved = lib.save_workflow(wf)
            self.assertEqual(saved.id, "search_google_images")
            self.assertTrue(lib_path.exists())

            # Reload from disk
            lib2 = WorkflowLibrary(path=str(lib_path))
            self.assertEqual(len(lib2.list_workflows()), 1)
            self.assertEqual(lib2.get_latest().id, "search_google_images")
            self.assertEqual(lib2.find("latest").id, "search_google_images")
            self.assertEqual(lib2.find("google images").id, "search_google_images")

            # Parameter override substitution
            prompt = lib2.build_execution_prompt(
                saved,
                overrides={"search_query": "golden retrievers"},
                extra_instruction="Download the first image",
            )
            self.assertIn("golden retrievers", prompt)
            self.assertNotIn("{{search_query}}", prompt)
            self.assertIn("Download the first image", prompt)

    def test_text_buffer_coalescing_and_backspace(self) -> None:
        rec = WorkflowRecorder(bridge=_DummyBridge())
        rec._recording = True
        rec._started_at = 100.0

        class _Ev:
            def __init__(self, name: str):
                self.event_type = "down"
                self.name = name

        for ch in ["c", "a", "t", "z", "backspace", "s"]:
            rec._on_key_event(_Ev(ch))
        rec._flush_text_buffer()

        typed_events = [e for e in rec._events if e.kind == "type"]
        self.assertEqual(len(typed_events), 1)
        self.assertEqual(typed_events[0].text, "cats")

    def test_generalize_workflow_falls_back_on_429(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            advisor = System2Advisor.__new__(System2Advisor)
            advisor.model = "gemini-flash-latest"
            advisor.fallback_model = "gemini-3.1-flash-lite"
            advisor._exhausted_models = set()
            advisor.memory = MagicMock()

            advisor._types = MagicMock()

            expected_wf = GeneralizedWorkflow(
                id="draw_square_paint",
                name="Draw Square in Paint",
                summary="Selects the Rectangle tool in Paint and draws a square.",
                parameters=[],
                steps=[
                    GeneralizedStep(
                        step_number=1,
                        intent="Select Rectangle tool",
                        action_hint="click_ui",
                        target_app="Paint",
                        target_control_hint="Button: Rectangle",
                    )
                ],
                apps_used=["Paint"],
            )

            called_models = []

            def _fake_generate_content(model, contents, config):
                called_models.append(model)
                if model == "gemini-flash-latest":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                resp = MagicMock()
                resp.text = expected_wf.model_dump_json()
                return resp

            advisor._client = MagicMock()
            advisor._client.models.generate_content.side_effect = _fake_generate_content

            session = RecordedSession(
                started_at=10.0,
                ended_at=15.0,
                events=[
                    RecordedEvent(timestamp=11.0, kind="click", window_title="Paint", control_label="Button: Rectangle", x_norm=280, y_norm=80, keyframe_index=1),
                ],
                keyframes=[(1, b"\xff\xd8\xff\xe0img")],
            )

            wf = asyncio.run(advisor.generalize_workflow(session))
            self.assertIsNotNone(wf)
            self.assertEqual(wf.id, "draw_square_paint")
            self.assertEqual(called_models, ["gemini-flash-latest", "gemini-3.1-flash-lite"])
            self.assertIn("gemini-flash-latest", advisor._exhausted_models)


if __name__ == "__main__":
    unittest.main()
