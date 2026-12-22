"""Unit tests for v19 Open-Source Ecosystem upgrades (Episodic FTS5 Memory, Local OCR, Stdio MCP Hub, Local UI-TARS Grounder)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from config import AppConfig
from episodic_memory import EpisodicMemoryStore
import ast
from local_ocr import LocalOCRGrounder, OCRBox
from mcp_client import MCPClientHub
from visual_grounder import BestOfNVisualGrounder, parse_coordinate_candidates


def _dummy_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(30, 30, 30)).save(buf, format="JPEG")
    return buf.getvalue()


class TestV19Ecosystem(unittest.TestCase):
    def test_episodic_memory_rules_dedup_and_fts5_recall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "episodic.db")
            mem = EpisodicMemoryStore(db_path=db)

            rid1, is_new1 = mem.remember_rule("Never double-click unless explicitly asked.", scope="global")
            rid2, is_new2 = mem.remember_rule("never double-click unless explicitly asked.", scope="global")
            self.assertGreater(rid1, 0)
            self.assertTrue(is_new1)
            self.assertEqual(rid1, rid2)
            self.assertFalse(is_new2)

            rid3, is_new3 = mem.remember_rule("Drag chess pieces smoothly instead of clicking twice.", scope="chess")
            self.assertTrue(is_new3)
            self.assertNotEqual(rid3, rid1)

            eid = mem.record_episode(
                app_key="wps",
                goal="Create a new Docs file",
                outcome="SUCCESS",
                lesson="Click + New without refocusing parent window so the Docs popup stays open.",
            )
            self.assertGreater(eid, 0)

            recalled = mem.recall(query="chess pieces", app_key="chess", limit=6)
            joined = "\n".join(recalled)
            self.assertIn("Drag chess pieces", joined)
            self.assertIn("Never double-click", joined)

            fts_recalled = mem.recall(query="popup Docs", app_key="desktop", limit=6)
            self.assertTrue(any("Docs popup" in item for item in fts_recalled))

            ctx = mem.format_for_context(query="chess", app_key="chess", limit=4)
            self.assertIn("REMEMBERED USER RULES & MEMORY:", ctx)

    def test_local_ocr_match_target_box(self) -> None:
        boxes = [
            OCRBox(text="File", left=10, top=10, right=50, bottom=30, score=0.98),
            OCRBox(text="Submit Order", left=800, top=900, right=960, bottom=940, score=0.95),
            OCRBox(text="Cancel", left=600, top=900, right=700, bottom=940, score=0.92),
        ]
        hit = LocalOCRGrounder.match_target_box(boxes, "Button: Submit Order", img_w=1000, img_h=1000)
        self.assertIsNotNone(hit)
        xn, yn, matched, score = hit
        self.assertEqual(xn, 880)
        self.assertEqual(yn, 920)
        self.assertEqual(matched, "Submit Order")
        self.assertGreaterEqual(score, 0.9)

        miss = LocalOCRGrounder.match_target_box(boxes, "Nonexistent Setting", img_w=1000, img_h=1000)
        self.assertIsNone(miss)

    def test_stdio_mcp_hub_end_to_end_mock_server(self) -> None:
        mock_server_code = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line: continue\n"
            "    msg = json.loads(line)\n"
            "    rid = msg.get('id')\n"
            "    m = msg.get('method')\n"
            "    if m == 'initialize':\n"
            "        out = {'jsonrpc':'2.0','id':rid,'result':{'protocolVersion':'2024-11-05','capabilities':{}}}\n"
            "    elif m == 'tools/list':\n"
            "        out = {'jsonrpc':'2.0','id':rid,'result':{'tools':[{'name':'echo_text','description':'Echoes input'}]}}\n"
            "    elif m == 'tools/call':\n"
            "        txt = (msg.get('params') or {}).get('arguments', {}).get('text', '')\n"
            "        out = {'jsonrpc':'2.0','id':rid,'result':{'content':[{'type':'text','text':'ECHO:' + txt}]}}\n"
            "    else:\n"
            "        continue\n"
            "    sys.stdout.write(json.dumps(out) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "mcp_servers.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "mock_srv": {
                                "enabled": True,
                                "command": sys.executable,
                                "args": ["-u", "-c", mock_server_code],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            hub = MCPClientHub(config_path=str(cfg_path))
            try:
                # Call tool directly before list_all_tools to verify RLock does not deadlock
                ok, out = hub.call_tool("mock_srv", "echo_text", {"text": "hello_v19"})
                self.assertTrue(ok, out)
                self.assertEqual(out, "ECHO:hello_v19")

                listing = hub.list_all_tools()
                self.assertIn("mock_srv", listing["configured_servers"])
                self.assertEqual(listing["tools"]["mock_srv"][0]["name"], "echo_text")
            finally:
                hub.close_all()

    def test_visual_grounder_local_ocr_fast_path_and_ui_tars_parser(self) -> None:
        # 1. Local OCR fast path short-circuits before System 2 / Decision 2
        mock_ocr = MagicMock()
        mock_ocr.find_text_norm.return_value = (333, 444, "Play Now", 0.96)
        mock_sys2 = MagicMock()
        grounder = BestOfNVisualGrounder(system2=mock_sys2, decision2=None, local_ocr=mock_ocr)
        res = grounder.locate_verified_target(_dummy_jpeg(), "Play Now", "Start game", "Chrome")
        self.assertIsNotNone(res)
        self.assertEqual(res[0], 333)
        self.assertEqual(res[1], 444)
        self.assertIn("local_ocr_fast", res[2])
        mock_sys2.propose_target_candidates.assert_not_called()

        # 2. Coordinate candidate parser supports JSON, UI-TARS <point>, and (x, y)
        self.assertEqual(parse_coordinate_candidates("[[120, 340], [500, 600]]"), [(120, 340), (500, 600)])
        self.assertEqual(parse_coordinate_candidates("Click <point>420 310</point>"), [(420, 310)])
        self.assertEqual(parse_coordinate_candidates("Target is at (815, 225)"), [(815, 225)])

        # 3. Optional local OpenAI-compatible UI-TARS endpoint
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": "Click <point>612 288</point>"}}]
        }
        fake_resp.raise_for_status.return_value = None
        grounder2 = BestOfNVisualGrounder(
            system2=None,
            decision2=None,
            local_ocr=None,
            local_grounder_url="http://127.0.0.1:8000/v1/chat/completions",
            local_grounder_model="ByteDance-Seed/UI-TARS-1.5-7B",
        )
        with patch("httpx.post", return_value=fake_resp) as mock_post:
            res2 = grounder2.locate_verified_target(_dummy_jpeg(), "Settings", "Open settings", "Chrome")
            self.assertIsNotNone(res2)
            self.assertEqual((res2[0], res2[1]), (612, 288))
            mock_post.assert_called_once()

    def test_v19_tool_declarations_and_config_fields(self) -> None:
        src = Path(__file__).resolve().parent.parent / "live_agent.py"
        tree = ast.parse(src.read_text(encoding="utf-8"))
        declared = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        declared.add(kw.value.value)
        for expected in ("remember_user_rule", "recall_memory", "list_mcp_tools", "call_mcp_tool"):
            self.assertIn(expected, declared)

        cfg = AppConfig(api_key="test")
        self.assertEqual(cfg.episodic_db_path, "memory/episodic.db")
        self.assertEqual(cfg.mcp_servers_path, "mcp_servers.json")
        self.assertTrue(cfg.enable_local_ocr)
        self.assertEqual(cfg.local_grounder_url, "")
        self.assertEqual(cfg.local_grounder_model, "")


if __name__ == "__main__":
    unittest.main()
