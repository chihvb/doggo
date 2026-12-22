"""Unit tests for v15 Hybrid 3-Channel Execution, Layout Guard, and Action Chunking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from programmatic_tools import (
    classify_file_path,
    classify_shell_command,
    read_local_file,
    run_shell_command,
    write_local_file,
)
from schemas import BoundingBox, SafetyTier, ScreenSnapshot, UIElement
from win_bridge import WindowsBridge


class TestV15Hybrid(unittest.TestCase):
    def test_shell_safety_classification(self) -> None:
        # Read-only safe
        self.assertEqual(classify_shell_command("git status")[0], SafetyTier.SAFE)
        self.assertEqual(classify_shell_command("dir")[0], SafetyTier.SAFE)
        self.assertEqual(classify_shell_command("Get-ChildItem")[0], SafetyTier.SAFE)
        # Chained or state-changing -> CONFIRM
        self.assertEqual(classify_shell_command("dir && echo hi")[0], SafetyTier.CONFIRM)
        self.assertEqual(classify_shell_command("Rename-Item a.txt b.txt")[0], SafetyTier.CONFIRM)
        # Obfuscated / destructive -> BLOCK
        self.assertEqual(classify_shell_command("powershell -enc SQBFAFgA1234567890")[0], SafetyTier.BLOCK)
        self.assertEqual(classify_shell_command("c^e^r^t^u^t^i^l -urlcache -f http://x")[0], SafetyTier.BLOCK)
        self.assertEqual(classify_shell_command("format c:")[0], SafetyTier.BLOCK)

    def test_file_safety_and_roundtrip(self) -> None:
        self.assertEqual(classify_file_path(".env", write=False)[0], SafetyTier.BLOCK)
        self.assertEqual(classify_file_path("C:\\Users\\me\\.ssh\\id_rsa", write=False)[0], SafetyTier.BLOCK)
        self.assertEqual(classify_file_path("C:\\Windows\\System32\\cmd.exe", write=True)[0], SafetyTier.BLOCK)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notes.txt"
            self.assertEqual(classify_file_path(str(p), write=True)[0], SafetyTier.SAFE)
            ok, msg = write_local_file(str(p), "hello v15")
            self.assertTrue(ok)
            self.assertIn("Wrote 9 chars", msg)
            # Overwriting an existing file now requires CONFIRM
            self.assertEqual(classify_file_path(str(p), write=True)[0], SafetyTier.CONFIRM)
            ok_r, content = read_local_file(str(p))
            self.assertTrue(ok_r)
            self.assertEqual(content, "hello v15")

    def test_run_shell_command_executes_safely(self) -> None:
        ok, out = run_shell_command("echo v15_ok", timeout_sec=5)
        self.assertTrue(ok)
        self.assertIn("v15_ok", out)

    def test_layout_guard_retargets_drifted_button_and_blocks_missing(self) -> None:
        bridge = WindowsBridge.__new__(WindowsBridge)
        snap = ScreenSnapshot(
            timestamp=1.0, window_title="Editor", width=1920, height=1080, dom_hash="h1"
        )

        # Case 1: Button did not move -> passes immediately
        bridge.inspect_point_label = MagicMock(return_value=("Editor", "Button: Save Document"))
        ok, x, y, note = bridge.verify_and_retarget_layout(100, 50, "Button: Save", snap)
        self.assertTrue(ok)
        self.assertEqual((x, y), (100, 50))
        self.assertEqual(note, "")

        # Case 2: Toolbar shifted right -> (100, 50) now holds "Delete", "Save" moved to (240, 50)
        bridge.inspect_point_label = MagicMock(return_value=("Editor", "Button: Delete"))
        bridge._uia_worker = MagicMock()
        bridge._uia_worker.extract.return_value = (
            "Editor",
            "app.exe",
            "Delete",
            [
                UIElement(
                    id=1,
                    name="Save",
                    control_type="Button",
                    bbox=BoundingBox(left=220, top=40, right=260, bottom=60),
                    is_enabled=True,
                )
            ],
        )
        ok2, x2, y2, note2 = bridge.verify_and_retarget_layout(100, 50, "Button: Save", snap)
        self.assertTrue(ok2)
        self.assertEqual((x2, y2), (240, 50))
        self.assertIn("LayoutGuard retargeted", note2)

        # Case 3: Button disappeared completely -> blocks stale click instead of clicking Delete!
        bridge._uia_worker.extract.return_value = ("Editor", "app.exe", "Delete", [])
        ok3, _, _, note3 = bridge.verify_and_retarget_layout(100, 50, "Button: Save", snap)
        self.assertFalse(ok3)
        self.assertIn("LAYOUT_DRIFT_BLOCKED", note3)

    def test_v15_tools_declared_in_live_agent(self) -> None:
        src = Path("live_agent.py").read_text(encoding="utf-8")
        for tool_name in ("run_action_batch", "run_shell_command", "read_local_file", "write_local_file"):
            self.assertIn(f'name="{tool_name}"', src)


if __name__ == "__main__":
    unittest.main()
