"""v21 Unit Tests: General-Purpose Browser-Use, SpecialistGrounder, Universal Viewport Nav,
Closed-Loop Diff/Critic, Atomic Macro Batching, Motion-Settled Waits, and Episodic Memory."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from general_benchmark import run_benchmark


class TestGeneralAgentV21(unittest.TestCase):
    def test_20_task_general_benchmark_suite_passes_100_pct(self) -> None:
        summary = run_benchmark()
        failed = [r for r in summary["results"] if not r["passed"]]
        self.assertEqual(
            summary["passed"],
            summary["total"],
            f"Failed general benchmark tasks: {failed}",
        )
        self.assertEqual(summary["total"], 20)

    def test_driver_browser_tools_read_navigate_batch_fill_and_tabs(self) -> None:
        from decision2_driver import Decision2Driver, EscalatedAction, FormFieldSpec
        from schemas import ScreenSnapshot

        bridge = MagicMock()
        dom = MagicMock()
        dom.extract_structured_content.return_value = (
            True,
            {"url": "https://example.com", "title": "Example", "headings": [{"tag": "h1", "text": "Hi"}], "tables": [], "links": [], "text_excerpt": "Hello"},
        )
        dom.batch_fill_form.return_value = (True, "CDP batch-filled 2/2 fields + submitted.")
        dom.navigate.return_value = (True, "Navigated active tab to https://example.com.")
        dom.wait_for_settled.return_value = (True, "Browser settled.")
        dom.list_tabs.return_value = [{"id": "1", "title": "Example", "url": "https://example.com"}]
        dom.switch_tab.return_value = (True, "Switched to tab 'Example'.")
        dom.new_tab.return_value = (True, "Opened new browser tab.")
        bridge.browser_dom = dom

        snap = ScreenSnapshot(timestamp=1.0, window_title="Example - Google Chrome", surface_kind="browser_dom", width=1920, height=1080, dom_hash="h_dom")
        drv = Decision2Driver(bridge=bridge, api_key="test", enable_omniparser=False, enable_memory=False, trajectory_log_dir="", confirm_action=lambda *_: True)

        ok1, _, note1 = drv._to_decision_and_exec(EscalatedAction(action="browser_read"), snap)
        self.assertTrue(ok1)
        self.assertIn("title=Example", note1)

        ok2, _, note2 = drv._to_decision_and_exec(
            EscalatedAction(
                action="browser_batch_fill",
                form_fields=[FormFieldSpec(dom_id=1, value="Alice"), FormFieldSpec(dom_id=2, value="a@b.com")],
                submit_dom_id=3,
            ),
            snap,
        )
        self.assertTrue(ok2)
        self.assertIn("2/2", note2)

        ok3, _, _ = drv._to_decision_and_exec(EscalatedAction(action="browser_navigate", app_or_url="https://example.com"), snap)
        self.assertTrue(ok3)
        dom.wait_for_settled.assert_called_once()

        ok4, _, note4 = drv._to_decision_and_exec(EscalatedAction(action="browser_tab", tab_action="list"), snap)
        self.assertTrue(ok4)
        self.assertIn("1 tabs", note4)

        ok5, _, _ = drv._to_decision_and_exec(EscalatedAction(action="browser_tab", tab_action="switch", window_title="Example"), snap)
        self.assertTrue(ok5)

        ok6, _, _ = drv._to_decision_and_exec(EscalatedAction(action="browser_tab", tab_action="new", app_or_url="https://news.ycombinator.com"), snap)
        self.assertTrue(ok6)

    def test_titlebar_close_fermer_and_reckless_hotkeys_are_blocked(self) -> None:
        from decision2_driver import build_candidates_for_snapshot
        from schemas import ActionType, BoundingBox, Decision, SafetyTier, ScreenSnapshot, UIElement, is_titlebar_close_element
        from win_bridge import WindowsBridge

        chrome_x = UIElement(id=10, name="Fermer", control_type="Button", bbox=BoundingBox(left=1875, top=0, right=1920, bottom=40))
        page_x = UIElement(id=11, name="Fermer", control_type="Button", bbox=BoundingBox(left=840, top=260, right=875, bottom=295))
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="OpenGuessr - Google Chrome",
            surface_kind="browser_canvas",
            width=1920,
            height=1080,
            elements=[chrome_x, page_x],
            dom_hash="h_close",
        )
        # 1. Chrome's top-right Fermer X is filtered out of UIA tables & Decision2 candidates; page popup Fermer stays!
        self.assertTrue(is_titlebar_close_element(chrome_x, snap))
        self.assertFalse(is_titlebar_close_element(page_x, snap))
        tbl = snap.compact_element_table()
        self.assertNotIn("[10] Button: Fermer", tbl)
        self.assertIn("[11] Button: Fermer", tbl)
        cands, _ = build_candidates_for_snapshot(snap)
        self.assertNotIn("el_10", cands)
        self.assertIn("el_11", cands)

        # 2. WindowsBridge hard-blocks titlebar Fermer click AND extreme top-right raw X click, but allows webpage Fermer!
        dec_bad_el = Decision(action=ActionType.CLICK, target_element_id=10, target_label="Fermer", safety_tier=SafetyTier.SAFE)
        self.assertIsNotNone(WindowsBridge._check_reckless_close_click(dec_bad_el, snap, 1898, 20))
        dec_bad_raw = Decision(action=ActionType.CLICK, x_norm=990, y_norm=15, safety_tier=SafetyTier.SAFE)
        self.assertIsNotNone(WindowsBridge._check_reckless_close_click(dec_bad_raw, snap, 1900, 16))
        dec_ok_page = Decision(action=ActionType.CLICK, target_element_id=11, target_label="Fermer", safety_tier=SafetyTier.SAFE)
        self.assertIsNone(WindowsBridge._check_reckless_close_click(dec_ok_page, snap, 857, 278))

        # 3. Modal Fermer button IS allowed when modal dialog is open
        modal_snap = snap.model_copy(update={"modal_dialog_title": "Enregistrer sous"})
        self.assertFalse(is_titlebar_close_element(chrome_x, modal_snap))
        self.assertIsNone(WindowsBridge._check_reckless_close_click(dec_bad_el, modal_snap, 1898, 20))

        # 4. Destructive close hotkeys blocked unless explicitly user-approved
        dec_alt_f4 = Decision(action=ActionType.HOTKEY, hotkey=["alt", "f4"], safety_tier=SafetyTier.SAFE)
        self.assertIsNotNone(WindowsBridge._check_reckless_close_hotkey(dec_alt_f4, ["alt", "f4"]))
        dec_ctrl_q = Decision(action=ActionType.HOTKEY, hotkey=["ctrl", "q"], safety_tier=SafetyTier.SAFE)
        self.assertIsNotNone(WindowsBridge._check_reckless_close_hotkey(dec_ctrl_q, ["ctrl", "q"]))
        dec_esc = Decision(action=ActionType.HOTKEY, hotkey=["esc"], safety_tier=SafetyTier.SAFE)
        self.assertIsNone(WindowsBridge._check_reckless_close_hotkey(dec_esc, ["esc"]))

    def test_driver_refuses_premature_done_when_verifier_rejects(self) -> None:
        from decision2_driver import Decision2Driver
        from general_benchmark import _make_jpeg
        from schemas import ScreenSnapshot

        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        img = _make_jpeg()
        snap = ScreenSnapshot(timestamp=1.0, window_title="Notepad", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="same", clean_jpeg_bytes=img)
        bridge.capture_snapshot.return_value = (snap, False)
        drv = Decision2Driver(bridge=bridge, api_key="test", max_steps=3, enable_omniparser=False, enable_memory=False, trajectory_log_dir="")
        drv.decision2 = MagicMock()
        drv.decision2.recommended_cooldown_sec.return_value = 0.0
        drv.decision2._img_block.return_value = {"type": "image"}
        # Model falsely claims done=0.96 on every step, while verifier rejects (0.30)!
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_enter", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.96}},
            20.0,
            100,
        )
        drv.decision2.verify_mark_done.return_value = (False, 0.30, 10.0, 40)
        res = drv.run_goal("Finish editing the document")
        self.assertFalse(res.done)

    def test_stolen_sota_upgrades_dom_uia_patterns_office_com_and_compact_refs(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from browser_dom import _EXTRACT_DOM_JS
        from decision2_driver import Decision2Driver, EscalatedAction, StallReflection
        from office_com import execute_office_action
        from schemas import BoundingBox, BrowserDOMElement, ScreenSnapshot, UIElement
        from win_bridge import WindowsBridge

        # 1. browser-use style occlusion, dedup & iframe traversal in _EXTRACT_DOM_JS
        self.assertIn("elementFromPoint", _EXTRACT_DOM_JS)
        self.assertIn("hasTaggedInteractiveAncestor", _EXTRACT_DOM_JS)
        self.assertIn("contentDocument", _EXTRACT_DOM_JS)

        # 2. vercel-labs/agent-desktop style @dN/@eN compact ref tree (with titlebar close filtered)
        chrome_x = UIElement(id=9, name="Fermer", control_type="Button", bbox=BoundingBox(left=1875, top=0, right=1920, bottom=40))
        save_btn = UIElement(id=12, name="Save", control_type="Button", bbox=BoundingBox(left=100, top=100, right=180, bottom=140), is_selected=True)
        dom_in = BrowserDOMElement(dom_id=3, tag="input", role="textbox", name="Email", value="a@b.com", editable=True, x=300, y=200, width=200, height=32)
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="App",
            browser_url="https://example.com",
            surface_kind="browser_dom",
            width=1920,
            height=1080,
            elements=[chrome_x, save_btn],
            dom_elements=[dom_in],
            dom_hash="h_ref",
        )
        refs = snap.compact_ref_tree()
        self.assertIn('@d3 textbox "Email" val="a@b.com"', refs)
        self.assertIn('@e12 Button "Save"', refs)
        self.assertIn("[SEL]", refs)
        self.assertNotIn("@e9", refs)

        # 3. UFO-style native UIA pattern dispatch + titlebar safety block
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge.dry_run = False
        bridge._uia_worker = MagicMock()
        bridge._uia_worker.invoke_pattern.return_value = (True, "UIA TogglePattern.Toggle on 'Save'.")
        ok_p, msg_p = bridge.invoke_uia_pattern(12, snap, pattern="toggle")
        self.assertTrue(ok_p)
        self.assertIn("TogglePattern", msg_p)
        ok_blk, msg_blk = bridge.invoke_uia_pattern(9, snap, pattern="invoke")
        self.assertFalse(ok_blk)
        self.assertIn("BLOCKED_SAFETY", msg_blk)

        # 4. UFO-style Office COM / CSV / Word bridge + safety block on .env
        with tempfile.TemporaryDirectory() as td:
            csv_path = str(Path(td) / "sheet.csv")
            ok_w, _ = execute_office_action("excel_write", json.dumps({"A1": "Item", "B1": "Price", "A2": "Book", "B2": 25}), file_path=csv_path)
            self.assertTrue(ok_w)
            ok_r, data_s = execute_office_action("excel_read", "", file_path=csv_path)
            self.assertTrue(ok_r)
            self.assertIn("Book", data_s)

            txt_path = str(Path(td) / "doc.txt")
            ok_wa, _ = execute_office_action("word_append", json.dumps({"text": "Hello UFO"}), file_path=txt_path)
            self.assertTrue(ok_wa)
            ok_wr, txt_out = execute_office_action("word_read", "", file_path=txt_path)
            self.assertTrue(ok_wr)
            self.assertIn("Hello UFO", txt_out)

            ok_env, env_msg = execute_office_action("word_read", "", file_path=str(Path(td) / ".env"))
            self.assertFalse(ok_env)
            self.assertIn("BLOCKED", env_msg)

            # Driver dispatches both uia_pattern and office_action cleanly
            drv = Decision2Driver(bridge=bridge, api_key="test", enable_omniparser=False, enable_memory=False, trajectory_log_dir="")
            ok_du, _, _ = drv._to_decision_and_exec(EscalatedAction(action="uia_pattern", element_id=12, uia_pattern="toggle"), snap)
            self.assertTrue(ok_du)
            ok_do, _, do_note = drv._to_decision_and_exec(EscalatedAction(action="office_action", office_op="excel_read", file_path=csv_path), snap)
            self.assertTrue(ok_do)
            self.assertIn("Book", do_note)

        # 5. Agent-S evidence-first critic schema + windows_mcp preset in mcp_servers.example.json
        r = StallReflection(observed_evidence="Button grayed out", diagnosis="Wrong tab", forbidden_repeat="click Save", next_strategy="Switch tab", switch_channel="uia_pattern")
        self.assertEqual(r.switch_channel, "uia_pattern")
        mcp_cfg = json.loads(Path(__file__).resolve().parents[1].joinpath("mcp_servers.example.json").read_text(encoding="utf-8"))
        self.assertIn("windows_mcp", mcp_cfg["mcpServers"])
        self.assertIn("playwright", mcp_cfg["mcpServers"])

    def test_mcp_server_exposes_autonomous_decision2_and_game_step_tools(self) -> None:
        from mcp_server import DesktopMCPServer
        from schemas import ScreenSnapshot

        bridge = MagicMock()
        bridge.capture_snapshot.return_value = (
            ScreenSnapshot(timestamp=1.0, window_title="Minecraft Classic", surface_kind="browser_canvas", width=1920, height=1080, dom_hash="h_mc"),
            True,
        )
        srv = DesktopMCPServer(bridge=bridge)
        tools = [t["name"] for t in srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]]
        for expected in ("desktop_game_step", "desktop_run_autonomous", "desktop_steer_autonomous", "desktop_stop_autonomous"):
            self.assertIn(expected, tools)

        # Stopping when nothing is running returns clean OK
        stop_res = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "desktop_stop_autonomous", "arguments": {}}})
        self.assertFalse(stop_res["result"]["isError"])

    def test_realtime_2tier_strategic_manager_advances_milestones_without_premature_stop(self) -> None:
        import asyncio
        from realtime_loop import RealtimeAutonomousController, StrategicManagerUpdate

        bridge = MagicMock()
        d2 = MagicMock()
        motor = MagicMock()
        ctrl = RealtimeAutonomousController(
            bridge=bridge,
            decision2=d2,
            motor=motor,
            manager_api_key="test-key",
            manager_interval_sec=5.0,
        )
        ctrl.memory.goal = "Play Minecraft infinitely and build a castle"
        ctrl.memory.current_subgoal = "Find flat land"
        ctrl._query_manager_sync = MagicMock(
            return_value=StrategicManagerUpdate(
                observed_state="Standing on a flat grassy hilltop",
                subgoal_completed=True,
                completed_milestone="Reached flat hilltop",
                next_subgoal="Build 4-block stone base walls",
                steering_hint="Select slot 1 stone and right-click to place base walls",
                overall_goal_done=False,
            )
        )
        asyncio.run(ctrl._run_manager_cycle(b"\xff\xd8\xff\xd9"))
        self.assertEqual(ctrl.memory.manager_cycles, 1)
        self.assertEqual(ctrl.memory.current_subgoal, "Build 4-block stone base walls")
        self.assertTrue(any("Reached flat hilltop" in m for m in ctrl.memory.milestones))
        self.assertIn("Select slot 1 stone", list(ctrl.memory.steering_hints)[-1])
        self.assertFalse(ctrl._stop_event.is_set())


if __name__ == "__main__":
    unittest.main()
