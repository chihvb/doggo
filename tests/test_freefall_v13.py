"""Unit tests for v13 Freefall hardening: Shell obfuscation guard, Background mode, Password redaction, and MCP stdio server."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from decisions_model import HybridDecisionsModel, deobfuscate_windows_shell
from mcp_server import DesktopMCPServer
from schemas import (
    ActionType,
    BoundingBox,
    Decision,
    LiveObservation,
    SafetyTier,
    ScreenSnapshot,
    UIElement,
)
from win_bridge import WindowsBridge


class TestFreefallV13(unittest.TestCase):
    def test_windows_shell_obfuscation_blocked(self) -> None:
        self.assertIn("del /s", deobfuscate_windows_shell("d^e^l /s /q C:\\Windows"))
        self.assertIn("rm -rf", deobfuscate_windows_shell("r`m -r`f /"))

        model = HybridDecisionsModel(trajectory_log_dir=None)
        snap = ScreenSnapshot(timestamp=1.0, window_title="Windows PowerShell", width=1920, height=1080, dom_hash="h1")

        # 1. Caret-obfuscated destructive cmd
        obs1 = LiveObservation(
            screen_summary="Run command",
            suggested_action=ActionType.TYPE,
            text_to_type="d^e^l /f /q C:\\Users\\test\\*.*",
            confidence=0.95,
        )
        d1 = model.decide("clean files", snap, obs1, [])
        self.assertEqual(d1.safety_tier, SafetyTier.BLOCK)

        # 2. PowerShell -EncodedCommand / -enc
        obs2 = LiveObservation(
            screen_summary="Run encoded powershell",
            suggested_action=ActionType.TYPE,
            text_to_type="powershell -NoP -enc SQBFAFgAIAAoAE4AZQB3AC0ATwBiAGoAZQBjAHQAKQA=",
            confidence=0.95,
        )
        d2 = model.decide("run script", snap, obs2, [])
        self.assertEqual(d2.safety_tier, SafetyTier.BLOCK)

    def test_background_mode_invokes_uia_without_moving_mouse(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge.dry_run = False
        bridge.execution_mode = "background"
        bridge.human_guard = None
        bridge.screen_hud = MagicMock()
        bridge._pyautogui = MagicMock()
        bridge._uia_worker = MagicMock()
        bridge._uia_worker.invoke_background.return_value = (True, "Background UIA invoked 'Save'.")

        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Notepad",
            width=1920,
            height=1080,
            dom_hash="h2",
            elements=[
                UIElement(
                    id=5,
                    name="Save",
                    control_type="Button",
                    bbox=BoundingBox(left=100, top=100, right=180, bottom=130),
                )
            ],
        )
        dec = Decision(action=ActionType.CLICK, target_element_id=5, target_label="Save")
        ok, msg = bridge.execute(dec, snap)
        self.assertTrue(ok)
        self.assertIn("Background UIA", msg)
        bridge._pyautogui.click.assert_not_called()
        bridge._pyautogui.moveTo.assert_not_called()

    def test_mcp_server_initialize_list_and_safety_gate(self) -> None:
        fake_bridge = MagicMock()
        fake_bridge.capture_snapshot.return_value = (
            ScreenSnapshot(
                timestamp=1.0,
                window_title="PowerShell",
                width=1920,
                height=1080,
                dom_hash="hmcp",
                elements=[
                    UIElement(
                        id=1,
                        name="Delete All Files",
                        control_type="Button",
                        bbox=BoundingBox(left=10, top=10, right=120, bottom=40),
                    )
                ],
            ),
            0.0,
        )
        srv = DesktopMCPServer(bridge=fake_bridge)

        init_res = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_res["result"]["serverInfo"]["name"], "win_live_computer_use")

        list_res = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in list_res["result"]["tools"]]
        self.assertIn("desktop_observe", tool_names)
        self.assertIn("browser_dom_action", tool_names)

        # Sensitive delete button MUST be blocked from unattended MCP execution
        call_res = srv.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "desktop_click", "arguments": {"element_id": 1, "label": "Delete All Files"}},
            }
        )
        self.assertIn("NEEDS_PHYSICAL_CONFIRMATION", call_res["result"]["content"][0]["text"])
        fake_bridge.execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
