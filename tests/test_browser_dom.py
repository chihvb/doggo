"""Unit tests for the zero-dependency Chrome DevTools Protocol (CDP) live DOM bridge."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from browser_dom import BrowserDOMClient, _LocalCDPWebSocket, _WS_GUID, is_chromium_window
from schemas import BrowserDOMElement, ScreenSnapshot


def _start_mock_cdp_ws_server(handler_fn):
    """Spin up a real local RFC 6455 WebSocket server on an ephemeral port to test _LocalCDPWebSocket end-to-end."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(5)
    stop = threading.Event()

    def _recv_exact(conn, n):
        buf = bytearray()
        while len(buf) < n:
            c = conn.recv(n - len(buf))
            if not c:
                raise EOFError
            buf.extend(c)
        return bytes(buf)

    def _send_unmasked_text(conn, text: str):
        data = text.encode("utf-8")
        hdr = bytearray([0x81])
        if len(data) < 126:
            hdr.append(len(data))
        elif len(data) < 65536:
            hdr.append(126)
            hdr.extend(struct.pack("!H", len(data)))
        else:
            hdr.append(127)
            hdr.extend(struct.pack("!Q", len(data)))
        conn.sendall(bytes(hdr) + data)

    def _loop():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                raw = b""
                while b"\r\n\r\n" not in raw:
                    raw += conn.recv(4096)
                key = ""
                for line in raw.decode("ascii", errors="ignore").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                while True:
                    b1, b2 = _recv_exact(conn, 2)
                    masked = bool(b2 & 0x80)
                    ln = b2 & 0x7F
                    if ln == 126:
                        ln = struct.unpack("!H", _recv_exact(conn, 2))[0]
                    elif ln == 127:
                        ln = struct.unpack("!Q", _recv_exact(conn, 8))[0]
                    mkey = _recv_exact(conn, 4) if masked else b""
                    payload = _recv_exact(conn, ln)
                    if masked:
                        payload = bytes(b ^ mkey[i % 4] for i, b in enumerate(payload))
                    req = json.loads(payload.decode("utf-8"))
                    resp = handler_fn(req)
                    _send_unmasked_text(conn, json.dumps({"id": req["id"], "result": resp}))
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        srv.close()

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return port, stop


class TestBrowserDOMBridge(unittest.TestCase):
    def test_chromium_window_detection(self) -> None:
        self.assertTrue(is_chromium_window("Google Images - Google Chrome"))
        self.assertTrue(is_chromium_window("GitHub - Microsoft Edge"))
        self.assertTrue(is_chromium_window("Docs - Brave"))
        self.assertFalse(is_chromium_window("Sans titre - Paint"))
        self.assertFalse(is_chromium_window("File Explorer"))

    def test_snapshot_formats_live_dom_elements(self) -> None:
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Google - Google Chrome",
            browser_url="https://www.google.com/",
            width=1920,
            height=1080,
            dom_hash="abc",
            dom_elements=[
                BrowserDOMElement(
                    dom_id=1,
                    tag="textarea",
                    role="combobox",
                    name="Search",
                    editable=True,
                    x=640,
                    y=300,
                ),
                BrowserDOMElement(
                    dom_id=2,
                    tag="a",
                    role="link",
                    name="Images",
                    href="https://images.google.com/",
                    x=820,
                    y=45,
                ),
            ],
        )
        table = snap.compact_element_table()
        self.assertIn("Active Browser URL: https://www.google.com/", table)
        self.assertIn("[DOM #1] <textarea> Search (editable)", table)
        self.assertIn("[DOM #2] <a> Images (href='https://images.google.com/')", table)

    def test_local_cdp_websocket_end_to_end(self) -> None:
        methods_seen = []

        def _handle(req):
            methods_seen.append(req["method"])
            if req["method"] == "Runtime.evaluate":
                return {
                    "result": {
                        "value": {
                            "url": "https://example.com/",
                            "title": "Example",
                            "elements": [
                                {
                                    "dom_id": 1,
                                    "tag": "button",
                                    "role": "button",
                                    "name": "Sign In",
                                    "editable": False,
                                    "x": 200,
                                    "y": 150,
                                    "width": 80,
                                    "height": 32,
                                }
                            ],
                        }
                    }
                }
            return {}

        ws_port, stop_ws = _start_mock_cdp_ws_server(_handle)
        try:
            # Start mock HTTP /json/list endpoint
            class _Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps(
                        [
                            {
                                "type": "page",
                                "title": "Example",
                                "url": "https://example.com/",
                                "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/1",
                            }
                        ]
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format, *args):
                    pass

            httpd = HTTPServer(("127.0.0.1", 0), _Handler)
            http_port = httpd.server_address[1]
            http_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            http_thread.start()
            try:
                client = BrowserDOMClient(port=http_port, enabled=True)
                url, els = client.extract_dom("Example - Google Chrome")
                self.assertEqual(url, "https://example.com/")
                self.assertEqual(len(els), 1)
                self.assertEqual(els[0].name, "Sign In")

                ok, msg = client.navigate("google.com", "Example - Google Chrome")
                self.assertTrue(ok)
                self.assertIn("https://google.com", msg)
                self.assertIn("Page.navigate", methods_seen)
            finally:
                httpd.shutdown()
                httpd.server_close()
        finally:
            stop_ws.set()


if __name__ == "__main__":
    unittest.main()
