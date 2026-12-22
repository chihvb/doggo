"""End-to-end unit tests for v10: Chrome Extension WS server, HumanInputGuard, and Multimodal System 2."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from unittest.mock import MagicMock

from browser_dom import BrowserDOMClient, _LocalCDPWebSocket, _ws_read_frame, _ws_send_frame
from human_guard import HumanInputGuard
from system2_learner import ScreenInspectionResult, System2Advisor


class TestBrowserV10(unittest.TestCase):
    def test_chrome_extension_websocket_bridge_end_to_end(self) -> None:
        client = BrowserDOMClient(port=0, extension_port=0, enabled=True, start_extension_server=True)
        try:
            srv_port = client._ext_server.port
            stop = threading.Event()

            # Simulate Chrome extension background.js connecting to ws://127.0.0.1:<srv_port>
            def _fake_extension():
                ws = _LocalCDPWebSocket(f"ws://127.0.0.1:{srv_port}/", timeout=2.0)
                try:
                    _ws_send_frame(ws._sock, json.dumps({"type": "hello", "client": "test_ext"}), masked=True)
                    while not stop.is_set():
                        try:
                            opcode, data = _ws_read_frame(ws._sock, ws._leftover)
                        except Exception:
                            break
                        if opcode != 0x1:
                            continue
                        req = json.loads(data.decode("utf-8"))
                        req_id = req.get("id")
                        cmd = req.get("cmd")
                        if cmd == "extract_dom":
                            res = {
                                "ok": True,
                                "url": "https://app.liya.store/orders",
                                "title": "Orders",
                                "elements": [
                                    {
                                        "dom_id": 1,
                                        "tag": "button",
                                        "role": "button",
                                        "name": "Confirm Order",
                                        "editable": False,
                                        "x": 400,
                                        "y": 300,
                                        "width": 120,
                                        "height": 36,
                                    }
                                ],
                            }
                        elif cmd == "click_dom":
                            res = {"ok": True, "message": f"Extension clicked [DOM #{req['dom_id']}]"}
                        elif cmd == "read_page":
                            res = {"ok": True, "url": "https://app.liya.store/orders", "title": "Orders", "text": "Order #1042"}
                        else:
                            res = {"ok": True, "message": "done"}
                        _ws_send_frame(ws._sock, json.dumps({"id": req_id, "result": res}), masked=True)
                finally:
                    ws.close()

            t = threading.Thread(target=_fake_extension, daemon=True)
            t.start()

            deadline = time.time() + 2.0
            while not client.extension_connected and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(client.extension_connected)

            url, els = client.extract_dom("Orders - Google Chrome")
            self.assertEqual(url, "https://app.liya.store/orders")
            self.assertEqual(len(els), 1)
            self.assertEqual(els[0].name, "Confirm Order")

            ok, msg = client.click_dom_element(1)
            self.assertTrue(ok)
            self.assertIn("DOM #1", msg)

            ok_p, page = client.read_page_text(500)
            self.assertTrue(ok_p)
            self.assertIn("Order #1042", page["text"])

            stop.set()
            t.join(timeout=1.0)
        finally:
            client.close()

    def test_human_guard_double_esc_and_agent_suppression(self) -> None:
        cancelled = []
        guard = HumanInputGuard(on_double_esc=lambda: cancelled.append(True))

        # Double Esc within 0.85s triggers cancel
        guard._on_esc_press(None)
        guard._on_esc_press(None)
        self.assertEqual(len(cancelled), 1)

        # Esc while agent is acting is ignored
        with guard.agent_acting(grace_sec=0.2):
            guard._on_esc_press(None)
            guard._on_esc_press(None)
        self.assertEqual(len(cancelled), 1)

    def test_multimodal_system2_screen_verification(self) -> None:
        advisor = System2Advisor.__new__(System2Advisor)
        advisor.model = "gemini-3.1-flash-lite"
        advisor.fallback_model = ""
        advisor._exhausted_models = set()
        advisor._types = MagicMock()

        expected = ScreenInspectionResult(
            verified=False,
            observation="Pin is currently placed in Tanzania instead of South Korea.",
            recommended_next_step="Click South Korea at (935, 760) before clicking GUESS.",
            target_x_norm=935,
            target_y_norm=760,
        )
        resp = MagicMock()
        resp.text = expected.model_dump_json()
        advisor._client = MagicMock()
        advisor._client.models.generate_content.return_value = resp

        out = asyncio.run(
            advisor.inspect_and_verify_screen(
                jpeg_bytes=b"\xff\xd8\xff\xe0img",
                question="Is the pin placed in South Korea?",
                goal="Play GeoGuessr",
                window_title="GeoGuessr - Google Chrome",
            )
        )
        self.assertIsNotNone(out)
        self.assertFalse(out["verified"])
        self.assertEqual(out["target_x_norm"], 935)



    def test_coarse_to_fine_crop_projection_math(self) -> None:
        from system2_learner import map_crop_norm_to_screen_norm

        # 1920x1080 screen, 340x340 crop centered near bottom-right (1580..1920, 740..1080)
        sx, sy = map_crop_norm_to_screen_norm(
            crop_x_norm=500,
            crop_y_norm=500,
            crop_box=(1580, 740, 1920, 1080),
            screen_w=1920,
            screen_h=1080,
        )
        # Center of (1580..1920) is 1750px -> 911/1000; center of (740..1080) is 910px -> 843/1000
        self.assertAlmostEqual(sx, 911, delta=1)
        self.assertAlmostEqual(sy, 843, delta=1)

    def test_human_guard_keyboard_takeover(self) -> None:
        paused = []
        guard = HumanInputGuard(on_human_takeover=lambda: paused.append(True))
        guard.set_watching(True)

        class _Ev:
            def __init__(self, name: str):
                self.event_type = "down"
                self.name = name

        # Control hotkeys F7-F10 must NOT trigger takeover
        guard._on_any_key(_Ev("f8"))
        self.assertEqual(len(paused), 0)

        # Agent's own keystroke must NOT trigger takeover
        with guard.agent_acting(grace_sec=0.2):
            guard._on_any_key(_Ev("a"))
        self.assertEqual(len(paused), 0)

        # After grace period expires, real human keystroke triggers takeover immediately
        time.sleep(0.25)
        guard._on_any_key(_Ev("a"))
        self.assertEqual(len(paused), 1)


if __name__ == "__main__":
    unittest.main()
