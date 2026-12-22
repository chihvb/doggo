"""Unit tests for v4 Decisions Model (dual grounding, pixel-diff, drag/move, safety gates)."""

from __future__ import annotations

import time
import unittest

from decisions_model import HybridDecisionsModel
from schemas import (
    ActionType,
    BoundingBox,
    LiveObservation,
    SafetyTier,
    ScreenSnapshot,
    StepRecord,
    UIElement,
    WindowInfo,
)


def _sample_snapshot(
    window_title: str = "Notepad",
    dom_hash: str = "hash_a",
    elements: list[UIElement] | None = None,
    frame_diff_ratio: float = 0.0,
) -> ScreenSnapshot:
    default_elements = [
        UIElement(
            id=1,
            name="File",
            control_type="MenuItem",
            bbox=BoundingBox(left=10, top=10, right=60, bottom=35),
        ),
        UIElement(
            id=2,
            name="Text Editor",
            control_type="Document",
            bbox=BoundingBox(left=10, top=40, right=800, bottom=600),
        ),
        UIElement(
            id=3,
            name="Delete All Files",
            control_type="Button",
            bbox=BoundingBox(left=100, top=10, right=220, bottom=35),
        ),
    ]
    return ScreenSnapshot(
        timestamp=time.time(),
        window_title=window_title,
        process_name="notepad.exe",
        width=1920,
        height=1080,
        cursor_x_norm=500,
        cursor_y_norm=500,
        frame_diff_ratio=frame_diff_ratio,
        elements=elements if elements is not None else default_elements,
        open_windows=[WindowInfo(hwnd=123, title="Notepad"), WindowInfo(hwnd=456, title="Google Chrome")],
        dom_hash=dom_hash,
    )


class TestHybridDecisionsModelV4(unittest.TestCase):
    def setUp(self) -> None:
        self.model = HybridDecisionsModel(trajectory_log_dir=None)

    def test_safe_click_uia(self) -> None:
        snap = _sample_snapshot()
        obs = LiveObservation(
            screen_summary="Notepad open",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[1],
            target_description="File menu",
            confidence=0.9,
        )
        decision = self.model.decide("Open File menu", snap, obs, [])
        self.assertEqual(decision.action, ActionType.CLICK)
        self.assertEqual(decision.target_element_id, 1)
        self.assertEqual(decision.safety_tier, SafetyTier.SAFE)

    def test_coordinate_fallback_and_move(self) -> None:
        snap = _sample_snapshot(window_title="Photoshop", elements=[])
        obs = LiveObservation(
            screen_summary="Hovering brush",
            suggested_action=ActionType.MOVE,
            x_norm=500,
            y_norm=250,
            target_description="Brush tool",
            confidence=0.88,
        )
        decision = self.model.decide("Hover brush", snap, obs, [])
        self.assertEqual(decision.action, ActionType.MOVE)
        self.assertEqual((decision.x_norm, decision.y_norm), (500, 250))
        self.assertIn("Mouse Cursor: norm (500, 500)", snap.compact_element_table())

    def test_drag_exempt_from_uia_only_stagnation(self) -> None:
        snap = _sample_snapshot(window_title="Paint", dom_hash="paint_hash", elements=[])
        obs = LiveObservation(
            screen_summary="Drawing stroke",
            suggested_action=ActionType.DRAG,
            x_norm=400,
            y_norm=400,
            drag_to_x_norm=500,
            drag_to_y_norm=450,
            confidence=0.9,
        )
        history = [
            StepRecord(
                step_index=i + 1,
                timestamp=time.time(),
                dom_hash="paint_hash",
                window_title="Paint",
                observation=obs,
                decision=self.model.decide("Draw cat", snap, obs, []),
                executed=True,
            )
            for i in range(5)
        ]
        decision = self.model.decide("Draw cat", snap, obs, history)
        self.assertEqual(decision.action, ActionType.DRAG)
        self.assertEqual(decision.safety_tier, SafetyTier.SAFE)

    def test_pixel_diff_prevents_false_click_stagnation(self) -> None:
        snap = _sample_snapshot(dom_hash="same_hash", frame_diff_ratio=0.02)
        obs = LiveObservation(
            screen_summary="Canvas updated",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[1],
            target_description="File",
            confidence=0.85,
        )
        history = [
            StepRecord(
                step_index=i + 1,
                timestamp=time.time(),
                dom_hash="same_hash",
                window_title="Notepad",
                observation=obs,
                decision=self.model.decide("Goal", snap, obs, []),
                executed=True,
            )
            for i in range(4)
        ]
        decision = self.model.decide("Goal", snap, obs, history)
        self.assertEqual(decision.action, ActionType.CLICK)

    def test_true_stagnation_escalates_when_zero_pixel_diff(self) -> None:
        snap = _sample_snapshot(dom_hash="same_hash", frame_diff_ratio=0.0)
        obs = LiveObservation(
            screen_summary="Still stuck",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[1],
            target_description="File",
            confidence=0.85,
        )
        history = [
            StepRecord(
                step_index=i + 1,
                timestamp=time.time(),
                dom_hash="same_hash",
                window_title="Notepad",
                observation=obs,
                decision=self.model.decide("Goal", snap, obs, []),
                executed=True,
            )
            for i in range(4)
        ]
        decision = self.model.decide("Goal", snap, obs, history)
        self.assertEqual(decision.action, ActionType.ASK_USER)
        self.assertEqual(decision.safety_tier, SafetyTier.CONFIRM)

    def test_launch_app_safe_vs_blocked(self) -> None:
        snap = _sample_snapshot()
        safe_obs = LiveObservation(
            screen_summary="Desktop",
            suggested_action=ActionType.LAUNCH_APP,
            app_or_url="notepad",
            confidence=0.95,
        )
        self.assertEqual(self.model.decide("Open Notepad", snap, safe_obs, []).safety_tier, SafetyTier.SAFE)

        blocked_obs = LiveObservation(
            screen_summary="Desktop",
            suggested_action=ActionType.LAUNCH_APP,
            app_or_url="regedit",
            confidence=0.95,
        )
        self.assertEqual(self.model.decide("Open Registry", snap, blocked_obs, []).safety_tier, SafetyTier.BLOCK)

    def test_confirm_and_block_gates(self) -> None:
        snap = _sample_snapshot()
        del_obs = LiveObservation(
            screen_summary="Toolbar",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[3],
            target_description="Delete All Files",
            confidence=0.92,
        )
        self.assertEqual(self.model.decide("Clean up", snap, del_obs, []).safety_tier, SafetyTier.CONFIRM)

        rm_obs = LiveObservation(
            screen_summary="Terminal",
            suggested_action=ActionType.TYPE,
            candidate_element_ids=[2],
            target_description="Text Editor",
            text_to_type="rm -rf /important",
            confidence=0.9,
        )
        self.assertEqual(self.model.decide("Run", snap, rm_obs, []).safety_tier, SafetyTier.BLOCK)

    def test_uia_name_first_override_beats_estimated_coords(self) -> None:
        snap = _sample_snapshot(
            window_title="Sans titre - Paint",
            elements=[
                UIElement(id=1, name="Ligne", control_type="Button", bbox=BoundingBox(left=480, top=80, right=500, bottom=100)),
                UIElement(id=2, name="Ovale", control_type="Button", bbox=BoundingBox(left=505, top=80, right=525, bottom=100)),
                UIElement(id=3, name="Rectangle", control_type="Button", bbox=BoundingBox(left=530, top=80, right=550, bottom=100)),
            ],
        )
        obs = LiveObservation(
            screen_summary="Clicking Oval",
            suggested_action=ActionType.CLICK,
            target_description="Ovale",
            x_norm=333,
            y_norm=104,
            confidence=0.90,
        )
        dec = self.model.decide("Select oval", snap, obs, [])
        self.assertEqual(dec.action, ActionType.CLICK)
        self.assertEqual(dec.target_element_id, 2)
        self.assertIsNone(dec.x_norm)

    def test_deterministic_close_window_action(self) -> None:
        snap = _sample_snapshot()
        obs = LiveObservation(
            screen_summary="Closing Downloads explorer",
            suggested_action=ActionType.CLOSE_WINDOW,
            window_title_query="Downloads",
            close_all_matches=True,
            confidence=0.95,
        )
        dec = self.model.decide("Close Downloads", snap, obs, [])
        self.assertEqual(dec.action, ActionType.CLOSE_WINDOW)
        self.assertEqual(dec.window_title_query, "Downloads")
        self.assertTrue(dec.close_all_matches)
        # CLOSE_WINDOW is an always-confirm action (Freefall-style safety gate).
        self.assertEqual(dec.safety_tier, SafetyTier.CONFIRM)

    def test_negation_safe_label_matching(self) -> None:
        snap = _sample_snapshot(
            window_title="Sans titre - Paint",
            elements=[
                UIElement(id=4, name="Enregistrer", control_type="Button", bbox=BoundingBox(left=240, top=30, right=280, bottom=55)),
            ],
        )
        obs = LiveObservation(
            screen_summary="Clicking Don't Save",
            suggested_action=ActionType.CLICK,
            target_description="Ne pas enregistrer",
            x_norm=504,
            y_norm=540,
            confidence=0.90,
        )
        dec = self.model.decide("Don't save", snap, obs, [])
        self.assertIsNone(dec.target_element_id)
        self.assertEqual((dec.x_norm, dec.y_norm), (504, 540))

    def test_type_rejects_non_editable_button(self) -> None:
        snap = _sample_snapshot(
            window_title="Google Images",
            elements=[
                UIElement(id=15, name="Google Account", control_type="Button", bbox=BoundingBox(left=1800, top=20, right=1860, bottom=60)),
                UIElement(id=32, name="Search", control_type="Edit", bbox=BoundingBox(left=500, top=300, right=1200, bottom=350)),
            ],
        )
        obs = LiveObservation(
            screen_summary="Typing search",
            suggested_action=ActionType.TYPE,
            candidate_element_ids=[15],
            target_description="Search",
            text_to_type="funny cat images",
            press_enter=True,
            confidence=0.90,
        )
        dec = self.model.decide("Search cats", snap, obs, [])
        self.assertEqual(dec.target_element_id, 32)



    def test_stale_element_id_rejected_when_arabic_label_contradicts(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="نادي غالاكسي الرياضي - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h_stale",
            elements=[
                UIElement(
                    id=20,
                    name="دليل التشغيل",
                    control_type="Button",
                    bbox=BoundingBox(left=700, top=60, right=780, bottom=92),
                ),
                UIElement(
                    id=21,
                    name="Home / X x.com",
                    control_type="TabItem",
                    bbox=BoundingBox(left=100, top=1000, right=250, bottom=1040),
                ),
            ],
        )
        obs = LiveObservation(
            screen_summary="Confirm deletion",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[20],
            target_description="نعم، تأكيد الحذف النهائي",
            confidence=0.90,
        )
        decision = model.decide("Delete the next row", snap, obs, [])
        # Must NOT click stale ID [20] 'دليل التشغيل' and must NOT randomly scroll the page!
        self.assertEqual(decision.action, ActionType.WAIT)
        self.assertIsNone(decision.target_element_id)

    def test_arabic_label_matches_correct_shifted_id(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="نادي غالاكسي الرياضي - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h_shift",
            elements=[
                UIElement(
                    id=19,
                    name="نعم، تأكيد الحذف النهائي",
                    control_type="Button",
                    bbox=BoundingBox(left=820, top=580, right=930, bottom=630),
                ),
                UIElement(
                    id=20,
                    name="إغلاق / Fermer",
                    control_type="Button",
                    bbox=BoundingBox(left=760, top=440, right=820, bottom=480),
                ),
            ],
        )
        obs = LiveObservation(
            screen_summary="Confirm deletion",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[20],  # Stale ID! Real button shifted to 19
            target_description="نعم، تأكيد الحذف النهائي",
            confidence=0.90,
        )
        decision = model.decide("Delete the next row", snap, obs, [])
        self.assertEqual(decision.action, ActionType.CLICK)
        self.assertEqual(decision.target_element_id, 19)



    def test_in_page_reduire_does_not_hijack_window_minimize_button(self) -> None:
        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="GeoGuessr - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h_cap",
            elements=[
                UIElement(
                    id=1,
                    name="Réduire",
                    control_type="Button",
                    bbox=BoundingBox(left=1785, top=0, right=1830, bottom=36),
                )
            ],
        )
        obs = LiveObservation(
            screen_summary="Shrink mini-map",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[29],
            target_description="Réduire",
            confidence=0.90,
        )
        decision = model.decide("Shrink the map", snap, obs, [])
        self.assertEqual(decision.action, ActionType.WAIT)
        self.assertIsNone(decision.target_element_id)


if __name__ == "__main__":
    unittest.main()
