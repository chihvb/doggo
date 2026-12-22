"""Unit tests for v20 pixel-perfect grounding, clean frame separation, local ROI diff, and surface-context handling."""

from __future__ import annotations

import io
import unittest
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from live_agent import _grounding_jpeg, _parse_steps_list, _pick_best_dom_element, detect_execution_profile, should_pre_aim_spatial
from local_ocr import LocalOCRGrounder, OCRBox
from schemas import ActionType, BoundingBox, BrowserDOMElement, Decision, SafetyTier, ScreenSnapshot, UIElement, snapshots_differ
from surface_context import classify_surface, should_refine_spatial_label
from system2_learner import System2Advisor, map_crop_norm_to_screen_norm
from visual_grounder import BestOfNVisualGrounder
from win_bridge import WindowsBridge


def _make_jpeg(w: int = 640, h: int = 360, color=(20, 24, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="JPEG")
    return buf.getvalue()


class TestV20Accuracy(unittest.TestCase):
    def test_surface_classification_all_profiles(self) -> None:
        s_map = classify_surface("OpenGuessr - Free GeoGuessr Alternative - Google Chrome", "chrome.exe", "https://openguessr.com", 10, 12)
        self.assertEqual(s_map.surface_kind, "browser_canvas")
        self.assertTrue(s_map.is_map)
        self.assertEqual(s_map.legacy_profile(), "canvas_game")

        s_paint = classify_surface("Sans titre - Paint", "mspaint.exe", "", 40, 0)
        self.assertEqual(s_paint.surface_kind, "desktop_canvas")
        self.assertTrue(s_paint.is_drawing_app)
        self.assertEqual(s_paint.stage2_crop_px, 260)

        s_chess = classify_surface("Play Chess Online - Google Chrome", "chrome.exe", "https://chess.com", 8, 20)
        self.assertEqual(s_chess.surface_kind, "browser_canvas")
        self.assertTrue(s_chess.is_board_game)

        s_dom = classify_surface("Inbox - Gmail - Google Chrome", "chrome.exe", "https://mail.google.com", 20, 35)
        self.assertEqual(s_dom.surface_kind, "browser_dom")
        self.assertEqual(s_dom.grounding_strategy, "dom_first")

        s_term = classify_surface("Windows PowerShell", "powershell.exe", "", 5, 0)
        self.assertEqual(s_term.surface_kind, "terminal_cli")

        s_shell = classify_surface("Desktop", "explorer.exe", "", 10, 0)
        self.assertEqual(s_shell.surface_kind, "desktop_shell")

        s_uia = classify_surface("Settings", "SystemSettings.exe", "", 45, 0, 1920, 1080)
        self.assertEqual(s_uia.surface_kind, "desktop_uia")
        self.assertEqual(s_uia.grounding_strategy, "uia_first")

        s_sparse = classify_surface("CustomDirectXApp", "app.exe", "", 1, 0, 1920, 1080)
        self.assertEqual(s_sparse.surface_kind, "desktop_canvas")
        self.assertEqual(s_sparse.grounding_strategy, "visual_precision")

    def test_should_refine_spatial_label_surface_aware(self) -> None:
        s_map = classify_surface("OpenGuessr - Google Chrome", "chrome.exe", "", 5, 5)
        # Generic blind canvas/map clicks stay fast (no VLM aiming)
        self.assertFalse(should_refine_spatial_label("map", s_map, None, "click"))
        self.assertFalse(should_refine_spatial_label("canvas", s_map, None, "click"))
        # Specific targets inside maps/games DO get surgical refinement
        self.assertTrue(should_refine_spatial_label("France", s_map, None, "click"))
        self.assertTrue(should_refine_spatial_label("Back to game", s_map, None, "click"))
        # UIA element_id clicks never trigger visual pre-aim
        self.assertFalse(should_refine_spatial_label("Save", s_map, 14, "click"))

        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="OpenGuessr - Google Chrome",
            width=1920,
            height=1080,
            dom_hash="h1",
        )
        self.assertEqual(detect_execution_profile(snap), "canvas_game")
        dec = Decision(action=ActionType.CLICK, target_label="Guess button", x_norm=880, y_norm=900, safety_tier=SafetyTier.SAFE, reason="test")
        self.assertTrue(should_pre_aim_spatial(dec, snap))

    def test_norm_screen_coordinate_round_trip_and_multimonitor(self) -> None:
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Paint",
            mon_left=1920,
            mon_top=0,
            width=1920,
            height=1080,
            dom_hash="h",
        )
        for xn, yn in [(0, 0), (250, 500), (500, 500), (875, 923), (1000, 1000)]:
            px, py = snap.norm_to_screen_xy(xn, yn)
            rx, ry = snap.screen_xy_to_norm(px, py)
            self.assertLessEqual(abs(rx - xn), 1)
            self.assertLessEqual(abs(ry - yn), 1)
            self.assertGreaterEqual(px, 1920)
            self.assertLess(px, 3840)

    def test_crop_projection_round_trip_precision(self) -> None:
        crop_box = (800, 400, 1060, 660)  # 260x260 native crop on 1920x1080
        # Exact center of crop (930, 530) -> screen norm
        sx, sy = map_crop_norm_to_screen_norm(500, 500, crop_box, 1920, 1080)
        self.assertEqual(sx, int(round(929.5 / 1919.0 * 1000.0)))
        self.assertEqual(sy, int(round(529.5 / 1079.0 * 1000.0)))

    def test_local_roi_diff_catches_tiny_toolbar_highlight(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge._last_gray_full = None
        bridge._pre_action_gray_full = None
        mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}

        img1 = Image.new("RGB", (1920, 1080), (240, 240, 240))
        d0, c0 = bridge._compute_local_roi_diff(img1, mon, None, 48)
        self.assertEqual((d0, c0), (0.0, 0))

        # Simulate clicking a 20x20 toolbar swatch at (941, 84) -> tiny 2px border change around it
        arr = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        arr[74:94, 931:951] = [20, 120, 220]  # 400px changed = only 0.019% globally!
        img2 = Image.fromarray(arr)
        ratio, changed = bridge._compute_local_roi_diff(img2, mon, (941, 84), 48)
        self.assertGreaterEqual(changed, 300)
        self.assertGreaterEqual(ratio, 0.03)

        before = ScreenSnapshot(timestamp=1.0, width=1920, height=1080, dom_hash="same")
        after = ScreenSnapshot(
            timestamp=2.0,
            width=1920,
            height=1080,
            dom_hash="same",
            frame_diff_ratio=0.0002,
            visual_change_blocks=2,
            local_roi_diff=ratio,
            local_roi_changed_pixels=changed,
        )
        self.assertTrue(snapshots_differ(before, after))

        after_unchanged = ScreenSnapshot(
            timestamp=2.0,
            width=1920,
            height=1080,
            dom_hash="same",
            frame_diff_ratio=0.0,
            visual_change_blocks=0,
            local_roi_diff=0.0,
            local_roi_changed_pixels=0,
        )
        self.assertFalse(snapshots_differ(before, after_unchanged))

    def test_grounding_jpeg_prefers_clean_bytes(self) -> None:
        clean = _make_jpeg(color=(10, 10, 10))
        som = _make_jpeg(color=(250, 0, 0))
        snap = ScreenSnapshot(timestamp=1.0, width=640, height=360, dom_hash="h", som_jpeg_bytes=som, clean_jpeg_bytes=clean)
        self.assertEqual(_grounding_jpeg(snap), clean)
        snap_legacy = ScreenSnapshot(timestamp=1.0, width=640, height=360, dom_hash="h", som_jpeg_bytes=som)
        self.assertEqual(_grounding_jpeg(snap_legacy), som)

    def test_ocr_and_dom_duplicate_label_proximity_disambiguation(self) -> None:
        boxes = [
            OCRBox(text="Delete", left=800, top=180, right=860, bottom=210, score=0.96),
            OCRBox(text="Delete", left=800, top=580, right=860, bottom=610, score=0.96),
        ]
        # Hint near row 2 must pick row 2!
        hit = LocalOCRGrounder.match_target_box(boxes, "Delete", img_w=1000, img_h=1000, hint_xy=(830, 590))
        self.assertIsNotNone(hit)
        self.assertGreater(hit[1], 550)

        # DOM duplicate disambiguation
        de1 = BrowserDOMElement(dom_id=1, tag="button", name="Delete", x=830, y=200, width=60, height=30)
        de2 = BrowserDOMElement(dom_id=2, tag="button", name="Delete", x=830, y=600, width=60, height=30)
        snap = ScreenSnapshot(timestamp=1.0, width=1000, height=1000, dom_hash="h", dom_elements=[de1, de2])
        picked = _pick_best_dom_element(snap, "Delete", x_norm=820, y_norm=595)
        self.assertIsNotNone(picked)
        self.assertEqual(picked.dom_id, 2)

    def test_best_of_n_does_not_blindly_short_circuit_tied_ocr(self) -> None:
        mock_ocr = MagicMock()
        # Two identical-score OCR hits without hint -> must rerank via Decision 2!
        mock_ocr.find_all_matches_norm.return_value = [
            (200, 300, "Open", 0.91),
            (700, 300, "Open", 0.91),
        ]
        mock_d2 = MagicMock()
        mock_d2.rerank_visual_candidates.return_value = (2, 0.94, 42.0)
        mock_sys2 = MagicMock()
        mock_sys2.propose_target_candidates.return_value = []

        grounder = BestOfNVisualGrounder(system2=mock_sys2, decision2=mock_d2, local_ocr=mock_ocr)
        res = grounder.locate_verified_target(_make_jpeg(), "Open", "Click right Open", "App", hint_xy=None)
        self.assertIsNotNone(res)
        self.assertEqual((res[0], res[1]), (700, 300))
        mock_d2.rerank_visual_candidates.assert_called_once()

    def test_multilingual_generic_canvas_skipped(self) -> None:
        s_paint = classify_surface("Sans titre - Paint", "mspaint.exe", "", 40, 0)
        for generic in ("Zone de dessin", "Toile", "canevas", "lienzo", "blank canvas"):
            self.assertFalse(should_refine_spatial_label(generic, s_paint, None, "click"), generic)

    def test_modal_detector_and_uia_selected_dom_hash(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        el_unselected = UIElement(id=1, name="Vert", control_type="ListItem", bbox=BoundingBox(left=900, top=70, right=960, bottom=100), is_selected=False)
        el_selected = UIElement(id=1, name="Vert", control_type="ListItem", bbox=BoundingBox(left=900, top=70, right=960, bottom=100), is_selected=True)
        h1 = bridge._compute_dom_hash("Sans titre - Paint", [el_unselected])
        h2 = bridge._compute_dom_hash("Sans titre - Paint", [el_selected])
        self.assertNotEqual(h1, h2)

        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Sans titre - Paint",
            modal_dialog_title="Sans titre - Paint [Save/Confirm Dialog]",
            width=1920,
            height=1080,
            elements=[el_selected],
            dom_hash=h2,
        )
        tbl = snap.compact_element_table()
        self.assertIn("MODAL DIALOG ACTIVE:", tbl)
        self.assertIn("[SELECTED]", tbl)

        btn_dont_save = UIElement(id=83, name="Ne pas enregistrer", control_type="Button", bbox=BoundingBox(left=900, top=550, right=1050, bottom=600))
        self.assertIn("Dialog", WindowsBridge._detect_modal_dialog(0, "Sans titre - Paint", [btn_dont_save]))
        self.assertEqual(WindowsBridge._detect_modal_dialog(0, "Sans titre - Paint", [el_selected]), "")
        self.assertEqual(WindowsBridge._detect_modal_dialog(0, "Enregistrer sous", []), "Enregistrer sous")

    def test_system2_rate_limit_cooldown(self) -> None:
        adv = System2Advisor.__new__(System2Advisor)
        adv.model = "gemini-flash-latest"
        adv.fallback_model = "gemini-3.1-flash-lite"
        adv._exhausted_models = set()
        adv._cooldown_until = {}
        adv._rate_cooldown_sec = 0.05
        adv._mark_rate_limited("gemini-flash-latest")
        self.assertEqual(adv._model_chain(), ["gemini-3.1-flash-lite"])
        import time as _t
        _t.sleep(0.10)
        self.assertEqual(adv._model_chain(), ["gemini-flash-latest", "gemini-3.1-flash-lite"])

    def test_parse_steps_list_handles_json_list_and_single_quotes(self) -> None:
        self.assertEqual(_parse_steps_list('[{"action": "click"}]'), [{"action": "click"}])
        self.assertEqual(_parse_steps_list([{"action": "drag"}]), [{"action": "drag"}])
        self.assertEqual(_parse_steps_list("[{'action': 'click', 'x': 500}]"), [{"action": "click", "x": 500}])
        self.assertEqual(_parse_steps_list("not valid"), [])

    def test_closed_dialog_cancel_never_remaps_to_titlebar_undo(self) -> None:
        from decisions_model import HybridDecisionsModel
        from schemas import LiveObservation

        dm = HybridDecisionsModel()
        undo_btn = UIElement(
            id=10,
            name="Annuler",
            control_type="Button",
            bbox=BoundingBox(left=330, top=25, right=370, bottom=55),
        )
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Sans titre - Paint",
            width=1920,
            height=1080,
            elements=[undo_btn],
            dom_hash="h_paint",
        )
        obs = LiveObservation(
            screen_summary="Click Cancel on closed Save dialog",
            suggested_action=ActionType.CLICK,
            candidate_element_ids=[34],  # Stale Save-dialog Cancel ID
            target_description="Annuler",
            confidence=0.9,
        )
        dec = dm.decide("Save badge", snap, obs, [])
        self.assertEqual(dec.action, ActionType.WAIT)
        self.assertIsNone(dec.target_element_id)

    def test_modal_buttons_pinned_and_d2_hard_filters_modal_candidates(self) -> None:
        from decision2_driver import build_candidates_for_snapshot
        from win_bridge import rank_uia_elements

        els = [
            UIElement(id=i + 1, name=f"Tool {i}", control_type="Button", bbox=BoundingBox(left=i * 10, top=80, right=i * 10 + 30, bottom=110))
            for i in range(120)
        ]
        dont_save = UIElement(id=999, name="Ne pas enregistrer", control_type="Button", bbox=BoundingBox(left=900, top=600, right=1040, bottom=640))
        els.append(dont_save)

        ranked = rank_uia_elements(els, max_elements=50)
        self.assertTrue(any(e.name == "Ne pas enregistrer" for e in ranked))

        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Sans titre - Paint",
            modal_dialog_title="Sans titre - Paint [Save/Confirm Dialog]",
            width=1920,
            height=1080,
            elements=ranked,
            dom_hash="h_modal",
        )
        cands, emap = build_candidates_for_snapshot(snap)
        # Hard modal filter: ONLY modal controls are exposed to Decision 2!
        self.assertEqual(len(cands), 1)
        self.assertIn("Ne pas enregistrer", next(iter(cands.values())))
        self.assertEqual(next(iter(emap.values())).name, "Ne pas enregistrer")

    def test_sharp_score_decoding_prevents_mean_collapse(self) -> None:
        from decision2_driver import score_answer_to_norm_sharp

        # Tail mass at bins 2..5 would pull global mean down to ~550, but peak is clearly bin 7 (700)!
        ans = {
            "score": 5.5,
            "probabilities": {"2": 0.05, "3": 0.08, "4": 0.12, "5": 0.15, "6": 0.14, "7": 0.42, "8": 0.04},
        }
        xn = score_answer_to_norm_sharp(ans)
        self.assertGreaterEqual(xn, 660)
        self.assertLessEqual(xn, 710)
        # Fallback to score * 100 when probabilities absent
        self.assertEqual(score_answer_to_norm_sharp({"score": 3.2}), 320)

    def test_unified_candidates_prioritize_dom_and_respect_modal(self) -> None:
        from decision2_driver import build_unified_candidates

        dom_els = [
            BrowserDOMElement(dom_id=1, tag="button", name="Search", x=400, y=100),
            BrowserDOMElement(dom_id=2, tag="input", role="textbox", name="Query", editable=True, x=250, y=100),
        ]
        uia_els = [
            UIElement(id=i + 1, name=f"ChromeTab {i}", control_type="TabItem", bbox=BoundingBox(left=i * 20, top=10, right=i * 20 + 60, bottom=35))
            for i in range(80)
        ]
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Google Chrome",
            width=1920,
            height=1080,
            elements=uia_els,
            dom_elements=dom_els,
            dom_hash="h_dom",
        )
        cands, emap, dmap = build_unified_candidates(snap, limit=180)
        self.assertIn("dom_1", dmap)
        self.assertIn("dom_2", dmap)
        self.assertIn("[EDIT]", cands["dom_2"])
        # UIA chrome pruned to <= 45 to keep Free Tier TPM compact
        self.assertLessEqual(len(emap), 45)

        # When modal is open, DOM elements are hidden and ONLY modal buttons remain
        dont_save = UIElement(id=99, name="Ne pas enregistrer", control_type="Button", bbox=BoundingBox(left=900, top=550, right=1040, bottom=600))
        modal_snap = ScreenSnapshot(
            timestamp=2.0,
            window_title="Google Chrome",
            modal_dialog_title="Leave site?",
            width=1920,
            height=1080,
            elements=[dont_save],
            dom_elements=dom_els,
            dom_hash="h_mod",
        )
        mcands, memap, mdmap = build_unified_candidates(modal_snap, limit=180)
        self.assertEqual(mdmap, {})
        self.assertEqual(len(memap), 1)
        self.assertIn("Ne pas enregistrer", next(iter(mcands.values())))

    def test_decision2_stage2_zoom_refine_and_clamp(self) -> None:
        from decision2_driver import Decision2Driver

        bridge = MagicMock()
        # Crop centered around (500, 500) on 1000x1000 -> (340..660, 340..660)
        bridge.capture_region_zoom_jpeg.return_value = (_make_jpeg(640, 640), (340, 340, 660, 660))
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, enable_zoom_refine=True)
        drv.decision2 = MagicMock()
        # Peak at bin 7 (700) on X and bin 3 (300) on Y inside crop -> (563, 436) on full screen
        drv.decision2.create_decision.return_value = (
            {
                "zx": {"score": 7.0, "probabilities": {"7": 0.9}},
                "zy": {"score": 3.0, "probabilities": {"3": 0.9}},
            },
            140.0,
            350,
        )
        snap = ScreenSnapshot(timestamp=1.0, window_title="Paint", width=1000, height=1000, dom_hash="h")
        rx, ry, zms = drv.refine_point_zoom_d2("Click center", snap, 500, 500)
        self.assertGreater(rx, 540)
        self.assertLess(ry, 460)
        self.assertAlmostEqual(zms, 140.0)

    def test_omniparser_bridge_cv_ocr_and_http_mock(self) -> None:
        from unittest.mock import patch
        from omniparser_bridge import OmniParserBridge

        # Synthetic image with two clear button-like rectangles for CV contour parser
        img = Image.new("RGB", (640, 360), (245, 245, 245))
        arr = np.asarray(img).copy()
        arr[40:80, 50:150] = (30, 90, 200)
        arr[40:80, 200:310] = (200, 60, 40)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")
        jpg = buf.getvalue()

        mock_ocr = MagicMock()
        mock_ocr.is_available.return_value = True
        mock_ocr._extract_boxes_cached.return_value = (
            640,
            360,
            [OCRBox(text="Save", left=52, top=48, right=148, bottom=72, score=0.95)],
        )
        bridge = OmniParserBridge(
            omniparser_url="",
            onnx_path="__no_such_model__.onnx",
            local_ocr=mock_ocr,
            enable_cv_icons=True,
        )
        self.assertEqual(bridge.active_backend_name(), "cv_ocr_builtin")
        elems = bridge.parse(jpg)
        self.assertGreaterEqual(len(elems), 2)
        self.assertEqual(elems[0].kind, "text")
        self.assertEqual(elems[0].label, "Save")
        self.assertTrue(any(e.kind == "icon" for e in elems))
        # Cached hit does not re-run OCR
        elems_cached = bridge.parse(jpg)
        self.assertEqual(elems_cached, elems)
        self.assertEqual(mock_ocr._extract_boxes_cached.call_count, 1)

        # Mocked HTTP OmniParser V2 response parsing
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "parsed_content_list": [
                {"type": "icon", "content": "Brush tool", "bbox": [0.1, 0.2, 0.2, 0.3], "score": 0.92},
                {"type": "text", "content": "Colors", "bbox": [0.5, 0.1, 0.6, 0.15], "score": 0.98},
            ]
        }
        http_bridge = OmniParserBridge(omniparser_url="http://127.0.0.1:9999/parse", local_ocr=mock_ocr)
        with patch("httpx.post", return_value=fake_resp) as m_post:
            http_elems = http_bridge.parse(jpg)
        m_post.assert_called_once()
        self.assertEqual(len(http_elems), 2)
        self.assertEqual(http_elems[0].label, "Brush tool")
        self.assertEqual((http_elems[0].x_norm, http_elems[0].y_norm), (150, 250))
        self.assertEqual(http_elems[1].kind, "text")
        self.assertEqual(http_bridge.active_backend_name(), "http:http://127.0.0.1:9999/parse")

    def test_split_goal_into_plan_steps(self) -> None:
        from decision2_driver import _split_goal_into_plan_steps

        numbered = _split_goal_into_plan_steps("Do this: 1) Open Paint 2) Draw green box 3) Save badge.png")
        self.assertEqual(numbered, ["Open Paint", "Draw green box", "Save badge.png"])

        clauses = _split_goal_into_plan_steps("Open Notepad; type the summary; then save the report")
        self.assertGreaterEqual(len(clauses), 3)

        single = _split_goal_into_plan_steps("Open Calculator")
        self.assertEqual(single, ["Open Calculator"])

        self.assertEqual(_split_goal_into_plan_steps(""), [])

    def test_decision2_plan_compactor_vis_click_clear_first_and_uitars_probe(self) -> None:
        from unittest.mock import patch
        from decision2_driver import Decision2Driver, EscalatedAction
        from omniparser_bridge import VisualElement

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Sans titre - Paint",
            width=1920,
            height=1080,
            dom_hash="h1",
            clean_jpeg_bytes=_make_jpeg(),
        )
        next_snap = ScreenSnapshot(
            timestamp=2.0,
            window_title="Sans titre - Paint",
            width=1920,
            height=1080,
            dom_hash="h2",
            clean_jpeg_bytes=_make_jpeg(color=(40, 40, 40)),
        )
        bridge.capture_snapshot.side_effect = [(snap, True), (next_snap, True)]

        drv = Decision2Driver(
            bridge=bridge,
            api_key="test",
            enable_memory=False,
            max_steps=1,
            trajectory_log_dir="",
            local_grounder_url="http://127.0.0.1:1/v1/chat/completions",
            local_grounder_model="ByteDance-Seed/UI-TARS-1.5-7B",
            enable_zoom_refine=False,
        )
        drv.omniparser = MagicMock()
        drv.omniparser.parse.return_value = [
            VisualElement(id=1, label="Fill bucket", kind="icon", x_norm=160, y_norm=90, w_norm=30, h_norm=30, score=0.9)
        ]
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2.create_decision.return_value = (
            {
                "action": {"choice": "vis_1", "confidence": 0.93},
                "is_safe": {"noul": 0.99},
                "goal_done": {"noul": 0.05},
            },
            120.0,
            300,
        )
        drv.decision2._img_block.return_value = {"type": "image"}

        res = drv.run_goal("1) Select fill bucket 2) Save badge.png")
        self.assertEqual(res.steps, 1)
        self.assertEqual(res.history[0].action, "vis_click")
        self.assertIsNotNone(drv.plan_manager.plan)
        self.assertEqual(len(drv.plan_manager.plan.steps), 2)
        exec_dec = bridge.execute.call_args[0][0]
        self.assertEqual((exec_dec.x_norm, exec_dec.y_norm), (160, 90))

        # Verify RollingStateCompactor recognizes changed=True / changed=False format
        compacted = drv.state_compactor.maybe_compact(
            6,
            [
                "Step 1 [decision2]: vis_click [VIS #1] Fill bucket -> ok=True, changed=True (ok)",
                "Step 2 [decision2]: click [9] Foo -> ok=True, changed=False (NO_EFFECT)",
            ],
            force=True,
        )
        self.assertIsNotNone(compacted)
        self.assertEqual(len(drv.state_compactor.state.verified_milestones), 1)
        self.assertEqual(len(drv.state_compactor.state.failed_approaches), 1)

        # Verify clear_first=True is forced on Save/Open modal typing
        modal_snap = ScreenSnapshot(
            timestamp=3.0,
            window_title="Enregistrer sous",
            modal_dialog_title="Enregistrer sous",
            width=1920,
            height=1080,
            dom_hash="h_modal",
        )
        act = EscalatedAction(action="type", text="badge.png", clear_first=False, press_enter=True)
        drv._to_decision_and_exec(act, modal_snap)
        modal_dec = bridge.execute.call_args[0][0]
        self.assertTrue(modal_dec.clear_first)

        # Verify UI-TARS probe fails fast when unreachable and caches False
        with patch("httpx.get", side_effect=ConnectionError("refused")) as m_get:
            self.assertFalse(drv._probe_uitars())
            self.assertFalse(drv._probe_uitars())
        self.assertEqual(m_get.call_count, 1)

        # Verify mocked UI-TARS hit returns parsed coordinates
        drv._uitars_reachable = True
        fake_uit = MagicMock()
        fake_uit.raise_for_status.return_value = None
        fake_uit.json.return_value = {"choices": [{"message": {"content": "[[412, 628]]"}}]}
        with patch("httpx.post", return_value=fake_uit):
            self.assertEqual(drv._ground_via_uitars(_make_jpeg(), "Fill bucket", "Paint"), (412, 628))

    def test_app_config_primary_driver_and_omniparser_defaults(self) -> None:
        from config import AppConfig

        cfg = AppConfig(api_key="x")
        self.assertEqual(cfg.primary_driver, "decision2")
        self.assertEqual(cfg.omniparser_url, "")

    def test_modal_type_auto_snaps_to_filename_edit_box(self) -> None:
        from decision2_driver import Decision2Driver, EscalatedAction

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, enable_omniparser=False)
        lbl = UIElement(id=10, name="Nom", control_type="Text", bbox=BoundingBox(left=200, top=600, right=260, bottom=625))
        edit = UIElement(id=11, name="Nom du fichier :", control_type="ComboBox", bbox=BoundingBox(left=270, top=600, right=700, bottom=625))
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Enregistrer sous",
            modal_dialog_title="Enregistrer sous",
            width=1920,
            height=1080,
            elements=[lbl, edit],
            dom_hash="h_save",
        )
        act = EscalatedAction(action="type", element_id=10, text=r"c:\tmp\notes_test.txt", press_enter=True)
        drv._to_decision_and_exec(act, snap)
        exec_dec = bridge.execute.call_args[0][0]
        self.assertEqual(exec_dec.target_element_id, 11)
        self.assertTrue(exec_dec.clear_first)

    def test_decision2_run_python_executes_safe_and_blocks_unsafe(self) -> None:
        from decision2_driver import Decision2Driver, EscalatedAction

        bridge = MagicMock()
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, enable_omniparser=False)
        snap = ScreenSnapshot(timestamp=1.0, window_title="Desktop", width=1920, height=1080, dom_hash="h")

        ok_safe, tgt, out = drv._to_decision_and_exec(
            EscalatedAction(action="run_python", text="print('render_ok:' + str(2 + 3))"),
            snap,
        )
        self.assertTrue(ok_safe)
        self.assertIn("run_python", tgt)
        self.assertIn("render_ok:5", out)

        ok_blk, _, out_blk = drv._to_decision_and_exec(
            EscalatedAction(action="run_python", text="import subprocess\nsubprocess.run(['dir'])"),
            snap,
        )
        self.assertFalse(ok_blk)
        self.assertIn("BLOCKED:", out_blk)

        bridge.paste_image_file.return_value = (True, "Copied and pasted via Ctrl+V.")
        ok_pi, tgt_pi, _ = drv._to_decision_and_exec(
            EscalatedAction(action="paste_image", file_path=r"c:\tmp\sample.png"),
            snap,
        )
        self.assertTrue(ok_pi)
        self.assertEqual(tgt_pi, r"paste_image:c:\tmp\sample.png")
        bridge.paste_image_file.assert_called_once_with(r"c:\tmp\sample.png")

    def test_dog_avatar_sprites_exist_and_resolve(self) -> None:
        from avatar_overlay import SPRITE_DIR, STATE_TO_SPRITE, resolve_sprite_path

        for state in ("idle", "listening", "thinking", "acting", "speaking", "done", "confirm", "muted", "sit", "laydown", "sleep", "silly", "throw", "catch"):
            p = resolve_sprite_path(state)
            self.assertIsNotNone(p, state)
            self.assertTrue(p.exists(), f"{state}: {p}")
            self.assertEqual(p.stem, STATE_TO_SPRITE[state])
        for loc in ("walk_1", "walk_2", "run_1", "run_2"):
            self.assertTrue((SPRITE_DIR / f"{loc}.png").exists(), loc)

    def test_steering_pause_check_holds_then_auto_resumes(self) -> None:
        from decision2_driver import Decision2Driver

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        snap = ScreenSnapshot(timestamp=1.0, window_title="Paint", width=1000, height=1000, dom_hash="h1", clean_jpeg_bytes=_make_jpeg())
        bridge.capture_snapshot.return_value = (snap, True)
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, max_steps=1, enable_omniparser=False, trajectory_log_dir="")
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_enter", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            50.0,
            100,
        )
        drv.decision2._img_block.return_value = {"type": "image"}

        checks = [True, True, False]
        seen = {"n": 0}

        def _pause() -> bool:
            seen["n"] += 1
            return checks.pop(0) if checks else False

        res = drv.run_goal("Press enter", pause_check=_pause)
        self.assertGreaterEqual(seen["n"], 3)
        self.assertEqual(res.steps, 1)

    def test_dog_overlay_windows_excluded_from_targets(self) -> None:
        from win_bridge import _AGENT_OVERLAY_TITLES, _AGENT_OVERLAY_WINDOW_TITLES

        for title in ("WinLiveDogAvatarOverlay", "WinLiveTextChat", "WinLiveTennisBall"):
            self.assertIn(title, _AGENT_OVERLAY_TITLES)
            self.assertIn(title, _AGENT_OVERLAY_WINDOW_TITLES)

    def test_geo_map_nav_supports_zoom_out_pan_zoom_in_pin_and_water_guard(self) -> None:
        from decision2_driver import Decision2Driver, MapNavAction, SpatialReasonedTarget

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        guess_btn = UIElement(id=33, name="Guess", control_type="Button", bbox=BoundingBox(left=1500, top=960, right=1800, bottom=1010))
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="OpenGuessr - Google Chrome",
            surface_kind="browser_canvas",
            width=1920,
            height=1080,
            elements=[guess_btn],
            dom_hash="h_og",
            clean_jpeg_bytes=_make_jpeg(),
        )
        bridge.capture_snapshot.return_value = (snap, True)
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, max_steps=7, enable_omniparser=False, trajectory_log_dir="")
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2._img_block.return_value = {"type": "image"}
        # Decision 2 eagerly wants to click Guess on every step!
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "el_33", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            50.0,
            100,
        )
        drv._reason_spatial_clue = MagicMock(
            return_value=SpatialReasonedTarget(guess_label="London, UK", clues="UK plates, Thames", x_norm=780, y_norm=760, map_visible=True)
        )
        drv._decide_map_nav_step = MagicMock(
            side_effect=[
                # 1. Zoomed too close on wrong area -> zoom_out
                MapNavAction(action="zoom_out", map_visible=True, current_view="North Sea", x_norm=650, y_norm=580, zoom_ticks=3),
                # 2. Still north of London -> pan south (drag UP)
                MapNavAction(action="pan", map_visible=True, current_view="Northern England", x_norm=650, y_norm=760, to_x_norm=650, to_y_norm=420),
                # 3. London visible -> zoom_in 2 ticks
                MapNavAction(action="zoom_in", map_visible=True, current_view="Southern England", x_norm=680, y_norm=600, zoom_ticks=2),
                # 4. Drop pin on London
                MapNavAction(action="pin", map_visible=True, current_view="Greater London", x_norm=680, y_norm=600),
                # 5. Water guard: refuse confirm_pin while pin sits on blue water -> forces zoom_out!
                MapNavAction(action="confirm_pin", map_visible=True, pin_visible=True, pin_on_water=True, actual_pin_location="English Channel", x_norm=680, y_norm=600),
                # 6. Reposition pin onto land
                MapNavAction(action="pin", map_visible=True, current_view="Greater London", x_norm=685, y_norm=585),
                # 7. Confirm valid land pin -> unlocks Guess!
                MapNavAction(action="confirm_pin", map_visible=True, pin_visible=True, pin_on_water=False, actual_pin_location="London, UK", x_norm=685, y_norm=585),
            ]
        )
        res = drv.run_goal("Play ONE round of OpenGuessr")
        acts = [h.action for h in res.history]
        self.assertEqual(acts, ["geo_zoom_out", "geo_pan", "geo_zoom_in", "geo_pin", "geo_zoom_out", "geo_pin_fix", "click"])

    def test_geo_pin_rejects_off_map_coords_and_locks_guess_after_verify(self) -> None:
        from decision2_driver import Decision2Driver, MapNavAction, SpatialReasonedTarget, _OG_MAP_BOX_NORM, _locate_on_ruled_box, render_ruled_box_jpeg

        # Verify grid-crop projection math exactly
        sx, sy = _locate_on_ruled_box(_OG_MAP_BOX_NORM, 500, 500)
        self.assertEqual((sx, sy), (696, 583))
        ruled, box_px = render_ruled_box_jpeg(_make_jpeg(1920, 1080), _OG_MAP_BOX_NORM)
        self.assertGreater(len(ruled), 1000)
        self.assertEqual(len(box_px), 4)

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        guess_btn = UIElement(id=33, name="Guess", control_type="Button", bbox=BoundingBox(left=1500, top=960, right=1800, bottom=1010))
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="OpenGuessr - Google Chrome",
            surface_kind="browser_canvas",
            width=1920,
            height=1080,
            elements=[guess_btn],
            dom_hash="h_og2",
            clean_jpeg_bytes=_make_jpeg(),
        )
        bridge.capture_snapshot.return_value = (snap, True)
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, max_steps=5, enable_omniparser=False, trajectory_log_dir="")
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2._img_block.return_value = {"type": "image"}
        # Decision 2 tries to click_xy (would overwrite pin!) on every step
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_click_xy", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            50.0,
            100,
        )
        drv._reason_spatial_clue = MagicMock(
            return_value=SpatialReasonedTarget(guess_label="Oregon, USA", clues="Willamette", x_norm=520, y_norm=470, map_visible=True)
        )
        drv._decide_map_nav_step = MagicMock(
            side_effect=[
                # Off-map / street photo -> hover_expand
                MapNavAction(action="pin", map_visible=False, x_norm=250, y_norm=400),
                # Valid pin -> zoom_in -> confirm_pin -> HARD-LOCKED Guess (NOT click_xy!)
                MapNavAction(action="pin", map_visible=True, x_norm=520, y_norm=470),
                MapNavAction(action="zoom_in", map_visible=True, x_norm=520, y_norm=470, zoom_ticks=2),
                MapNavAction(action="confirm_pin", map_visible=True, pin_visible=True, pin_on_water=False, actual_pin_location="Oregon, USA", x_norm=520, y_norm=470),
                MapNavAction(action="confirm_pin", map_visible=True, pin_visible=True, pin_on_water=False, actual_pin_location="Oregon, USA", x_norm=520, y_norm=470),
            ]
        )
        res = drv.run_goal("Play ONE round of OpenGuessr")
        acts = [h.action for h in res.history]
        self.assertEqual(acts[:4], ["hover_expand", "geo_pin", "geo_zoom_in", "click"])
        self.assertNotIn("click_xy", acts)

    def test_geo_dynamic_map_box_360_clue_pan_and_raised_nav_cap(self) -> None:
        import io
        from PIL import Image, ImageDraw
        from decision2_driver import Decision2Driver, MapNavAction, SpatialReasonedTarget, detect_map_box_norm

        # 1. Synthetic expanded minimap rectangle in OpenGuessr Google-Maps palette (ocean + mint land)
        img = Image.new("RGB", (1000, 600), (90, 95, 85))
        draw = ImageDraw.Draw(img)
        draw.rectangle([480, 190, 940, 490], fill=(96, 208, 228))   # ocean
        draw.rectangle([580, 230, 820, 420], fill=(187, 224, 208)) # mint land
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        det = detect_map_box_norm(buf.getvalue())
        self.assertIsNotNone(det)
        assert det is not None
        self.assertAlmostEqual(det[0], 480, delta=15)
        self.assertAlmostEqual(det[2], 940, delta=15)
        self.assertAlmostEqual(det[3], 817, delta=20)
        # Collapsed / dark frame must return None
        self.assertIsNone(detect_map_box_norm(_make_jpeg(1000, 600)))

        # 2. 360° clue panning fires on low-confidence/needs_pan, then raises nav cap to 14 on known city!
        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        guess_btn = UIElement(id=33, name="Guess", control_type="Button", bbox=BoundingBox(left=1500, top=960, right=1800, bottom=1010))
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="OpenGuessr - Google Chrome",
            surface_kind="browser_canvas",
            width=1920,
            height=1080,
            elements=[guess_btn],
            dom_hash="h_og3",
            clean_jpeg_bytes=buf.getvalue(),
        )
        bridge.capture_snapshot.return_value = (snap, True)
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_memory=False, max_steps=16, enable_omniparser=False, trajectory_log_dir="")
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2._img_block.return_value = {"type": "image"}
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_click_xy", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            50.0,
            100,
        )
        drv._reason_spatial_clue = MagicMock(
            side_effect=[
                SpatialReasonedTarget(guess_label="UK", clues="generic trees", confidence="low", needs_pan=True),
                SpatialReasonedTarget(guess_label="London, UK", clues="TfL bus stop + red phone box", confidence="high", needs_pan=False),
            ]
        )
        seen_caps = []
        seen_boxes = []

        def _fake_nav(*args, **kwargs):
            seen_caps.append(kwargs.get("max_steps"))
            seen_boxes.append(kwargs.get("map_box_norm"))
            if len(seen_caps) < 13:
                return MapNavAction(action="pan", map_visible=True, current_view="UK", x_norm=600, y_norm=700, to_x_norm=600, to_y_norm=400)
            if len(seen_caps) == 13:
                return MapNavAction(action="pin", map_visible=True, current_view="Greater London", x_norm=500, y_norm=500)
            return MapNavAction(action="confirm_pin", map_visible=True, pin_visible=True, pin_on_water=False, actual_pin_location="London, UK", x_norm=500, y_norm=500)

        drv._decide_map_nav_step = MagicMock(side_effect=_fake_nav)
        res = drv.run_goal("Play ONE round of OpenGuessr")
        self.assertEqual(res.history[0].action, "geo_clue_pan")
        # Confirm 2nd clue call received accumulated first clue context
        self.assertIn("UK", drv._reason_spatial_clue.call_args_list[1].kwargs.get("current_clue", ""))
        # Confirm raised nav cap (14) AND dynamic detected map box passed to navigator!
        self.assertEqual(seen_caps[0], 14)
        self.assertEqual(seen_boxes[0], det)
        self.assertEqual(res.history[-1].action, "click")


if __name__ == "__main__":
    unittest.main()
