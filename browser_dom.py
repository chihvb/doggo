"""Live Browser DOM bridge supporting BOTH:
  1. Zero-restart Chrome Extension WebSocket bridge (ws://127.0.0.1:9223) — works on your REAL,
     ALREADY-OPEN Chrome/Edge tabs with all existing logins and cookies!
  2. Chrome DevTools Protocol (CDP) fallback (http://127.0.0.1:9222) via launch_chrome_cdp.bat.

100% pure Python stdlib RFC 6455 WebSocket server + client — zero extra pip packages required.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import socket
import struct
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from schemas import BrowserDOMElement

logger = logging.getLogger(__name__)

CHROMIUM_WINDOW_HINTS = (
    "google chrome",
    "microsoft edge",
    "microsoft\u200b edge",
    "brave",
    "chromium",
    "opera",
    "vivaldi",
)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def is_chromium_window(window_title: str) -> bool:
    low = (window_title or "").lower()
    return any(hint in low for hint in CHROMIUM_WINDOW_HINTS)


def _ws_recv_exact(sock: socket.socket, n: int, leftover: bytearray) -> bytes:
    out = bytearray()
    if leftover:
        take = min(n, len(leftover))
        out.extend(leftover[:take])
        del leftover[:take]
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("WebSocket closed.")
        out.extend(chunk)
    return bytes(out)


def _ws_read_frame(sock: socket.socket, leftover: bytearray) -> Tuple[int, bytes]:
    b1, b2 = _ws_recv_exact(sock, 2, leftover)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _ws_recv_exact(sock, 2, leftover))[0]
    elif length == 127:
        length = struct.unpack("!Q", _ws_recv_exact(sock, 8, leftover))[0]
    mask_key = _ws_recv_exact(sock, 4, leftover) if masked else b""
    data = _ws_recv_exact(sock, length, leftover)
    if masked:
        data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
    return opcode, data


def _ws_send_frame(sock: socket.socket, text: str, masked: bool = False) -> None:
    payload = text.encode("utf-8")
    length = len(payload)
    header = bytearray([0x81])  # FIN + text
    mask_bit = 0x80 if masked else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if masked:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + payload)


class _LocalExtensionBridgeServer:
    """Zero-dependency local RFC 6455 WebSocket server (ws://127.0.0.1:9223) for our Chrome Extension."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9223) -> None:
        self.host = host
        self.port = port
        self._srv_sock: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None
        self._client_lock = threading.Lock()
        self._pending: Dict[int, Tuple[threading.Event, Dict[str, Any]]] = {}
        self._pending_lock = threading.Lock()
        self._req_id = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def connected(self) -> bool:
        with self._client_lock:
            return self._client_sock is not None

    def start(self) -> None:
        if self._thread is not None:
            return
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(4)
            srv.settimeout(0.4)
            self._srv_sock = srv
            self.port = srv.getsockname()[1]
        except Exception as exc:
            logger.warning("Chrome Extension WebSocket server could not bind port %d (%s).", self.port, exc)
            return

        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, name="chrome_ext_ws_server", daemon=True)
        self._thread.start()
        logger.info("Chrome Extension DOM bridge listening on ws://%s:%d", self.host, self.port)

    def stop(self) -> None:
        self._stop.set()
        with self._client_lock:
            if self._client_sock is not None:
                try:
                    self._client_sock.close()
                except Exception:
                    pass
                self._client_sock = None
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except Exception:
                pass
            self._srv_sock = None

    def _accept_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0)
            raw = b""
            while b"\r\n\r\n" not in raw:
                chunk = conn.recv(4096)
                if not chunk:
                    conn.close()
                    return
                raw += chunk
            header_bytes, rest = raw.split(b"\r\n\r\n", 1)
            leftover = bytearray(rest)
            key = origin = ""
            for line in header_bytes.decode("ascii", errors="ignore").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
                elif line.lower().startswith("origin:"):
                    origin = line.split(":", 1)[1].strip().lower()
            # Any web page can open a connection to this PC. A browser always says where it comes from, so only an
            # extension gets in: a page could otherwise pose as ours, invent page contents and read what is typed.
            if origin and not origin.startswith(("chrome-extension://", "extension://")):
                logger.warning("Refused a connection to the browser bridge from %s.", origin[:80])
                conn.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                conn.close()
                return
            if not key:
                conn.close()
                return
            accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )
            conn.settimeout(None)

            with self._client_lock:
                old = self._client_sock
                self._client_sock = conn
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            logger.info("Chrome Extension DOM Bridge CONNECTED! Live DOM active on your real Chrome tabs.")

            while not self._stop.is_set():
                opcode, data = _ws_read_frame(conn, leftover)
                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping
                    conn.sendall(bytes([0x8A, 0x00]))
                    continue
                if opcode == 0x1:  # Text
                    try:
                        msg = json.loads(data.decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    req_id = msg.get("id")
                    if req_id is not None:
                        with self._pending_lock:
                            slot = self._pending.get(int(req_id))
                        if slot is not None:
                            ev, holder = slot
                            holder["result"] = msg.get("result")
                            ev.set()
        except Exception:
            pass
        finally:
            with self._client_lock:
                if self._client_sock is conn:
                    self._client_sock = None
                    logger.info("Chrome Extension DOM Bridge disconnected.")
            try:
                conn.close()
            except Exception:
                pass

    def request(self, payload: Dict[str, Any], timeout: float = 1.6) -> Optional[Dict[str, Any]]:
        with self._client_lock:
            sock = self._client_sock
        if sock is None:
            return None
        ev = threading.Event()
        holder: Dict[str, Any] = {}
        with self._pending_lock:
            self._req_id += 1
            req_id = self._req_id
            self._pending[req_id] = (ev, holder)
        msg = dict(payload)
        msg["id"] = req_id
        try:
            with self._client_lock:
                if self._client_sock is not sock:
                    return None
                _ws_send_frame(sock, json.dumps(msg), masked=False)
            if ev.wait(timeout=timeout):
                res = holder.get("result")
                return res if isinstance(res, dict) else None
            return None
        except Exception:
            return None
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)


class _LocalCDPWebSocket:
    """Minimal pure-stdlib RFC 6455 WebSocket client for localhost CDP endpoints."""

    def __init__(self, ws_url: str, timeout: float = 1.5) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 9222
        path = parsed.path or "/"
        if parsed.query:
            path += f"?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._msg_id = 0

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        header_buf = b""
        while b"\r\n\r\n" not in header_buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket handshake closed unexpectedly.")
            header_buf += chunk

        header_part, rest = header_buf.split(b"\r\n\r\n", 1)
        self._leftover = bytearray(rest)
        status_line = header_part.split(b"\r\n", 1)[0].decode("ascii", errors="ignore")
        if "101" not in status_line:
            raise ConnectionError(f"CDP WebSocket handshake rejected: {status_line}")

    def __enter__(self) -> "_LocalCDPWebSocket":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._msg_id += 1
        req_id = self._msg_id
        _ws_send_frame(self._sock, json.dumps({"id": req_id, "method": method, "params": params or {}}), masked=True)
        while True:
            opcode, data = _ws_read_frame(self._sock, self._leftover)
            if opcode == 0x8:
                raise ConnectionError("CDP WebSocket closed.")
            if opcode == 0x9:
                self._sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if opcode == 0x1:
                msg = json.loads(data.decode("utf-8", errors="replace"))
                if msg.get("id") == req_id:
                    if "error" in msg:
                        raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                    return msg.get("result", {})


_EXTRACT_DOM_JS = r"""
(() => {
  const MAX_ITEMS = __MAX_ITEMS__;
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 720;
  function clearTags(doc) {
    try {
      for (const el of doc.querySelectorAll('[data-gemini-dom-id]')) el.removeAttribute('data-gemini-dom-id');
      for (const f of doc.querySelectorAll('iframe')) {
        try { if (f.contentDocument) clearTags(f.contentDocument); } catch (_) {}
      }
    } catch (_) {}
  }
  clearTags(document);
  const INTERACTIVE_TAGS = new Set(['A', 'BUTTON', 'INPUT', 'TEXTAREA', 'SELECT', 'OPTION', 'SUMMARY']);
  const INTERACTIVE_ROLES = new Set(['button','link','textbox','searchbox','combobox','menuitem','tab','checkbox','radio','switch','option','slider','listbox']);
  const EDITABLE_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);
  function cleanText(s) { return (s || '').replace(/\s+/g, ' ').trim(); }
  function isVisible(el, ox, oy) {
    const win = el.ownerDocument?.defaultView || window;
    const st = win.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || st.pointerEvents === 'none' || parseFloat(st.opacity || '1') < 0.05) return false;
    const r = el.getBoundingClientRect();
    const l = r.left + ox, t = r.top + oy, b = r.bottom + oy, ri = r.right + ox;
    return r.width >= 6 && r.height >= 6 && b > 0 && t < vh && ri > 0 && l < vw;
  }
  function isInteractive(el) {
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') return false;
    if (el.tagName === 'INPUT' && (el.type || '').toLowerCase() === 'hidden') return false;
    if (INTERACTIVE_TAGS.has(el.tagName)) return true;
    const role = (el.getAttribute('role') || '').toLowerCase();
    return INTERACTIVE_ROLES.has(role) || el.isContentEditable || el.hasAttribute('onclick');
  }
  // browser-use style occlusion check: verify element isn't hidden under a modal/overlay/sticky header
  function isNotOccluded(el, doc, r) {
    try {
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const topEl = doc.elementFromPoint(cx, cy);
      if (!topEl) return true;
      return topEl === el || el.contains(topEl) || topEl.contains(el);
    } catch (_) { return true; }
  }
  // Deduplicate redundant inner clickable children when parent interactive control is already tagged
  function hasTaggedInteractiveAncestor(el) {
    let p = el.parentElement;
    while (p) {
      if (p.hasAttribute('data-gemini-dom-id')) return true;
      p = p.parentElement;
    }
    return false;
  }
  function getLabel(el) {
    return cleanText(el.getAttribute('aria-label') || el.getAttribute('title') || el.innerText || el.textContent || el.getAttribute('placeholder') || el.value || el.getAttribute('alt') || el.id || '').slice(0, 90);
  }
  const collected = [];
  const seen = new Set();
  function walk(root, doc, ox, oy) {
    if (!root || collected.length >= MAX_ITEMS) return;
    const w = doc.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
    let n = w.nextNode();
    while (n && collected.length < MAX_ITEMS) {
      if (isInteractive(n) && isVisible(n, ox, oy) && !hasTaggedInteractiveAncestor(n)) {
        const r = n.getBoundingClientRect();
        if (isNotOccluded(n, doc, r)) {
          const l = r.left + ox, t = r.top + oy;
          const k = `${Math.round(l/6)}:${Math.round(t/6)}:${Math.round(r.width/6)}:${Math.round(r.height/6)}`;
          if (!seen.has(k)) {
            const label = getLabel(n);
            const tag = n.tagName.toLowerCase();
            const role = (n.getAttribute('role') || '').toLowerCase();
            const itype = (n.getAttribute('type') || '').toLowerCase();
            const editable = Boolean((EDITABLE_TAGS.has(n.tagName) && !['button','submit','reset','checkbox','radio','file','image'].includes(itype)) || n.isContentEditable || role === 'textbox' || role === 'searchbox' || role === 'combobox');
            if (label || editable) {
              seen.add(k);
              const id = collected.length + 1;
              n.setAttribute('data-gemini-dom-id', String(id));
              collected.push({
                dom_id: id, tag, role: role || itype || tag, name: label,
                placeholder: cleanText(n.getAttribute('placeholder')).slice(0, 60),
                href: (n.tagName === 'A' && n.href) ? String(n.href).slice(0, 140) : '',
                value: (editable && typeof n.value === 'string') ? n.value.slice(0, 60) : '',
                editable, x: Math.round(l + r.width/2), y: Math.round(t + r.height/2),
                width: Math.round(r.width), height: Math.round(r.height),
              });
            }
          }
        }
      }
      if (n.shadowRoot) walk(n.shadowRoot, doc, ox, oy);
      if (n.tagName === 'IFRAME') {
        try {
          if (n.contentDocument && n.contentDocument.body) {
            const fr = n.getBoundingClientRect();
            walk(n.contentDocument.body, n.contentDocument, ox + fr.left, oy + fr.top);
          }
        } catch (_) {}
      }
      n = w.nextNode();
    }
  }
  walk(document.body || document.documentElement, document, 0, 0);
  return { url: window.location.href || '', title: document.title || '', elements: collected };
})()
"""


class BrowserDOMClient:
    """Unified live Browser DOM client: prefers Chrome Extension (port 9223), falls back to CDP (port 9222)."""

    def __init__(
        self,
        port: int = 9222,
        extension_port: int = 9223,
        enabled: bool = True,
        max_elements: int = 65,
        start_extension_server: bool = True,
    ) -> None:
        self.port = port
        self.extension_port = extension_port
        self.enabled = enabled
        self.max_elements = max_elements
        self._offline_until: float = 0.0
        self._ext_server: Optional[_LocalExtensionBridgeServer] = None
        if enabled and start_extension_server:
            self._ext_server = _LocalExtensionBridgeServer(port=extension_port)
            self._ext_server.start()

    def close(self) -> None:
        if self._ext_server is not None:
            self._ext_server.stop()

    @property
    def extension_connected(self) -> bool:
        return self._ext_server is not None and self._ext_server.connected

    def status_label(self) -> str:
        if self.extension_connected:
            return f"CONNECTED via Chrome Extension (ws://127.0.0.1:{self.extension_port})"
        if self._list_targets():
            return f"CONNECTED via CDP (port {self.port})"
        return f"listening for Chrome Extension (ws://127.0.0.1:{self.extension_port}) or CDP ({self.port})"

    def is_available(self) -> bool:
        return self.extension_connected or bool(self._list_targets())

    def _list_targets(self) -> List[Dict[str, Any]]:
        if not self.enabled or time.time() < self._offline_until:
            return []
        url = f"http://127.0.0.1:{self.port}/json/list"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=0.60) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(data, list):
                return [t for t in data if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
        except Exception:
            self._offline_until = time.time() + 3.0
        return []

    def _pick_target(self, window_title: str = "") -> Optional[Dict[str, Any]]:
        targets = self._list_targets()
        if not targets:
            return None
        clean_win = (window_title or "").strip().lower()
        for suffix in (" - google chrome", " - microsoft edge", " - microsoft\u200b edge", " - brave", " - chromium"):
            if clean_win.endswith(suffix):
                clean_win = clean_win[: -len(suffix)].strip()
                break
        if clean_win:
            for t in targets:
                title = (t.get("title") or "").strip().lower()
                if title and (title == clean_win or title in clean_win or clean_win in title):
                    return t
        for t in targets:
            if (t.get("url") or "").lower().startswith(("http://", "https://", "file://")):
                return t
        return targets[0]

    def _eval_js(self, ws_url: str, expression: str, timeout: float = 1.5) -> Any:
        with _LocalCDPWebSocket(ws_url, timeout=timeout) as ws:
            res = ws.call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(res["exceptionDetails"].get("text", "JS exception"))
            return res.get("result", {}).get("value")

    def extract_dom(self, window_title: str = "") -> Tuple[str, List[BrowserDOMElement]]:
        # 1. Prefer Chrome Extension bridge (works on real already-open Chrome tabs!)
        if self.extension_connected and self._ext_server is not None:
            res = self._ext_server.request({"cmd": "extract_dom", "max_items": self.max_elements}, timeout=1.2)
            if res and res.get("ok"):
                raw_els = res.get("elements") or []
                return str(res.get("url", "")), [BrowserDOMElement.model_validate(x) for x in raw_els]

        # 2. Fallback to CDP
        target = self._pick_target(window_title)
        if target is None:
            return "", []
        js = _EXTRACT_DOM_JS.replace("__MAX_ITEMS__", str(self.max_elements))
        try:
            data = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=1.2)
            if not isinstance(data, dict):
                return "", []
            return str(data.get("url", "")), [BrowserDOMElement.model_validate(x) for x in (data.get("elements") or [])]
        except Exception as exc:
            logger.debug("CDP DOM extract skipped (%s).", exc)
            return "", []

    def click_dom_element(self, dom_id: int, window_title: str = "", double_click: bool = False) -> Tuple[bool, str]:
        if self.extension_connected and self._ext_server is not None:
            res = self._ext_server.request(
                {"cmd": "click_dom", "dom_id": int(dom_id), "double_click": bool(double_click)},
                timeout=1.8,
            )
            if res is not None:
                return bool(res.get("ok")), str(res.get("message", ""))

        target = self._pick_target(window_title)
        if target is None:
            return False, "Browser DOM not connected. Load chrome_extension/ in chrome://extensions or run launch_chrome_cdp.bat."
        ws_url = target["webSocketDebuggerUrl"]
        locate_js = f"""
        (() => {{
          function findTagged(r, ox, oy){{
            const d=r.querySelector('[data-gemini-dom-id="{int(dom_id)}"]');
            if(d) return {{el:d, ox, oy}};
            for(const e of r.querySelectorAll('*')) {{
              if(e.shadowRoot){{ const h=findTagged(e.shadowRoot, ox, oy); if(h) return h; }}
              if(e.tagName==='IFRAME'){{ try {{ if(e.contentDocument){{ const fr=e.getBoundingClientRect(); const h=findTagged(e.contentDocument, ox+fr.left, oy+fr.top); if(h) return h; }} }} catch(_){{}} }}
            }}
            return null;
          }}
          const hit = findTagged(document, 0, 0);
          if (!hit) return null;
          const el = hit.el;
          el.scrollIntoView({{block:'center',inline:'center',behavior:'instant'}});
          const rc = el.getBoundingClientRect();
          return {{x: hit.ox + rc.left + rc.width/2, y: hit.oy + rc.top + rc.height/2, tag: el.tagName.toLowerCase()}};
        }})()
        """
        try:
            with _LocalCDPWebSocket(ws_url, timeout=2.0) as ws:
                info = ws.call("Runtime.evaluate", {"expression": locate_js, "returnByValue": True}).get("result", {}).get("value")
                if not info:
                    return False, f"DOM element #{dom_id} no longer exists."
                cx, cy = float(info["x"]), float(info["y"])
                for n in range(1, (2 if double_click else 1) + 1):
                    ws.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": n})
                    ws.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": n})
                return True, f"CDP clicked [DOM #{dom_id}] <{info['tag']}>."
        except Exception as exc:
            return False, f"CDP click failed: {exc}"

    def type_dom_element(
        self,
        dom_id: int,
        text: str,
        clear_first: bool = True,
        press_enter: bool = False,
        window_title: str = "",
    ) -> Tuple[bool, str]:
        if self.extension_connected and self._ext_server is not None:
            res = self._ext_server.request(
                {
                    "cmd": "type_dom",
                    "dom_id": int(dom_id),
                    "text": text,
                    "clear_first": bool(clear_first),
                    "press_enter": bool(press_enter),
                },
                timeout=2.0,
            )
            if res is not None:
                return bool(res.get("ok")), str(res.get("message", ""))

        target = self._pick_target(window_title)
        if target is None:
            return False, "Browser DOM not connected. Load chrome_extension/ in chrome://extensions."
        ws_url = target["webSocketDebuggerUrl"]
        focus_js = f"""
        (() => {{
          const el = document.querySelector('[data-gemini-dom-id="{int(dom_id)}"]');
          if (!el) return null;
          el.scrollIntoView({{block:'center',inline:'center',behavior:'instant'}});
          el.focus();
          if ({'true' if clear_first else 'false'} && 'value' in el) {{ el.value = ''; el.dispatchEvent(new Event('input', {{bubbles:true}})); }}
          const rc = el.getBoundingClientRect();
          return {{x: rc.left + rc.width/2, y: rc.top + rc.height/2}};
        }})()
        """
        try:
            with _LocalCDPWebSocket(ws_url, timeout=2.5) as ws:
                info = ws.call("Runtime.evaluate", {"expression": focus_js, "returnByValue": True}).get("result", {}).get("value")
                if not info:
                    return False, f"DOM input #{dom_id} not found."
                ws.call("Input.insertText", {"text": text})
                if press_enter:
                    ws.call("Input.dispatchKeyEvent", {"type": "rawKeyDown", "key": "Enter", "windowsVirtualKeyCode": 13})
                    ws.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "windowsVirtualKeyCode": 13})
                return True, f"CDP typed into [DOM #{dom_id}]."
        except Exception as exc:
            return False, f"CDP type failed: {exc}"

    def navigate(self, url: str, window_title: str = "") -> Tuple[bool, str]:
        if self.extension_connected and self._ext_server is not None:
            res = self._ext_server.request({"cmd": "navigate", "url": url}, timeout=2.0)
            if res is not None:
                return bool(res.get("ok")), str(res.get("message", ""))

        target = self._pick_target(window_title)
        if target is None:
            return False, "Browser DOM not connected."
        clean_url = url.strip()
        if not clean_url.startswith(("http://", "https://", "file://", "about:", "chrome://")):
            clean_url = "https://" + clean_url
        try:
            with _LocalCDPWebSocket(target["webSocketDebuggerUrl"], timeout=2.5) as ws:
                ws.call("Page.enable")
                ws.call("Page.navigate", {"url": clean_url})
            return True, f"Navigated active tab to {clean_url}."
        except Exception as exc:
            return False, f"CDP navigate failed: {exc}"

    def read_page_text(self, max_chars: int = 3500, window_title: str = "") -> Tuple[bool, Dict[str, Any]]:
        if self.extension_connected and self._ext_server is not None:
            res = self._ext_server.request({"cmd": "read_page", "max_chars": int(max_chars)}, timeout=2.0)
            if res is not None and res.get("ok"):
                return True, res

        target = self._pick_target(window_title)
        if target is None:
            return False, {"error": "Browser DOM not connected. Load chrome_extension/ in chrome://extensions."}
        js = f"(() => ({{url: location.href, title: document.title, text: (document.body?.innerText || '').slice(0, {int(max_chars)})}}))()"
        try:
            data = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=2.0)
            return (True, data) if isinstance(data, dict) else (False, {"error": "Empty page."})
        except Exception as exc:
            return False, {"error": f"CDP read failed: {exc}"}

    # ------------------------------------------------------------------
    # v21 General Browser-Use Primitives (AX Snapshot, Settle Wait,
    # Atomic Batch Form Fill, Structured Extraction, Multi-Tab Control)
    # ------------------------------------------------------------------

    def extract_accessibility_snapshot(
        self,
        window_title: str = "",
        max_nodes: int = 120,
    ) -> Tuple[str, str, List[Dict[str, Any]]]:
        """Extract a pruned, interactive-only Accessibility/DOM outline + node list.

        Returns (url, compact_text_tree, nodes). Works via CDP with shadow-DOM traversal
        and falls back cleanly to extract_dom() when connected through the Chrome extension.
        """
        target = self._pick_target(window_title)
        if target is not None:
            js = f"""
            (() => {{
              const vw = window.innerWidth || 1280, vh = window.innerHeight || 720;
              const nodes = [];
              let nextId = 1;
              function collect(root) {{
                const sel = 'a[href],button,input,textarea,select,[role],[contenteditable="true"],[tabindex]';
                for (const el of root.querySelectorAll(sel)) {{
                  if (nodes.length >= {int(max_nodes)}) return;
                  const st = getComputedStyle(el);
                  if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) continue;
                  const rc = el.getBoundingClientRect();
                  if (rc.width < 4 || rc.height < 4 || rc.bottom < -40 || rc.top > vh + 120) continue;
                  const existing = parseInt(el.getAttribute('data-gemini-dom-id') || '0', 10);
                  const id = existing > 0 ? existing : nextId++;
                  if (!existing) el.setAttribute('data-gemini-dom-id', String(id));
                  const tag = el.tagName.toLowerCase();
                  const role = el.getAttribute('role') || (tag === 'a' ? 'link' : tag === 'textarea' ? 'textbox' : tag === 'select' ? 'combobox' : tag === 'input' ? (el.type || 'textbox') : tag);
                  const name = (el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder') || (el.innerText || '').trim() || el.name || '').replace(/\\s+/g, ' ').slice(0, 80);
                  const val = ('value' in el && el.type !== 'password') ? String(el.value || '').slice(0, 60) : '';
                  const checked = (el.type === 'checkbox' || el.type === 'radio') ? !!el.checked : (el.getAttribute('aria-checked') === 'true' ? true : null);
                  const expanded = el.hasAttribute('aria-expanded') ? (el.getAttribute('aria-expanded') === 'true') : null;
                  const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true';
                  nodes.push({{
                    dom_id: id, role, tag, name, value: val, checked, expanded, disabled,
                    href: tag === 'a' ? String(el.href || '').slice(0, 120) : '',
                    x: Math.round(rc.left + rc.width / 2), y: Math.round(rc.top + rc.height / 2),
                  }});
                }}
                for (const el of root.querySelectorAll('*')) {{
                  if (el.shadowRoot && nodes.length < {int(max_nodes)}) collect(el.shadowRoot);
                }}
              }}
              collect(document);
              return {{url: location.href, title: document.title, nodes}};
            }})()
            """
            try:
                data = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=1.6)
                if isinstance(data, dict):
                    url = str(data.get("url", ""))
                    nodes = list(data.get("nodes") or [])
                    return url, self.format_accessibility_tree(url, str(data.get("title", "")), nodes), nodes
            except Exception as exc:
                logger.debug("CDP AX snapshot skipped (%s).", exc)

        # Fallback: derive AX outline from extract_dom (works via Chrome extension bridge too!)
        url, dom_els = self.extract_dom(window_title)
        nodes = [
            {
                "dom_id": e.dom_id,
                "role": e.role or e.tag,
                "tag": e.tag,
                "name": e.name,
                "value": e.value,
                "checked": None,
                "expanded": None,
                "disabled": False,
                "href": e.href,
                "x": e.x,
                "y": e.y,
            }
            for e in dom_els[:max_nodes]
        ]
        return url, self.format_accessibility_tree(url, window_title, nodes), nodes

    @staticmethod
    def format_accessibility_tree(url: str, title: str, nodes: List[Dict[str, Any]], max_lines: int = 80) -> str:
        """Render a compact, low-token interactive Accessibility tree block for planners."""
        lines = [f"PAGE: {title or '(untitled)'} | URL: {url or '(none)'}"]
        for n in nodes[:max_lines]:
            parts = [f"[DOM #{n.get('dom_id')}]", str(n.get("role") or n.get("tag") or "el")]
            nm = str(n.get("name") or "").strip()
            if nm:
                parts.append(f'"{nm}"')
            val = str(n.get("value") or "").strip()
            if val:
                parts.append(f'val="{val}"')
            if n.get("checked") is not None:
                parts.append(f"checked={str(bool(n['checked'])).lower()}")
            if n.get("expanded") is not None:
                parts.append(f"expanded={str(bool(n['expanded'])).lower()}")
            if n.get("disabled"):
                parts.append("DISABLED")
            lines.append(" ".join(parts))
        return "\n".join(lines)

    def wait_for_settled(
        self,
        window_title: str = "",
        timeout_s: float = 2.5,
        quiet_ms: int = 260,
    ) -> Tuple[bool, str]:
        """Wait until document.readyState==='complete' and DOM mutations stay quiet for quiet_ms."""
        target = self._pick_target(window_title)
        if target is None:
            return False, "Browser CDP not connected."
        max_ms = max(250, int(timeout_s * 1000))
        q_ms = max(80, int(quiet_ms))
        js = f"""
        new Promise((resolve) => {{
          const t0 = performance.now();
          let quietTimer = null;
          let done = false;
          const finish = (reason) => {{
            if (done) return;
            done = true;
            try {{ obs.disconnect(); }} catch(e) {{}}
            if (quietTimer) clearTimeout(quietTimer);
            resolve({{settled: true, reason, elapsed_ms: Math.round(performance.now() - t0), ready: document.readyState}});
          }};
          const bump = () => {{
            if (quietTimer) clearTimeout(quietTimer);
            if (document.readyState === 'complete') {{
              quietTimer = setTimeout(() => finish('dom_quiet'), {q_ms});
            }}
          }};
          const obs = new MutationObserver(() => bump());
          try {{ obs.observe(document.documentElement || document, {{subtree:true, childList:true, attributes:true}}); }} catch(e) {{}}
          if (document.readyState !== 'complete') {{
            window.addEventListener('load', () => bump(), {{once: true}});
          }}
          bump();
          setTimeout(() => finish('timeout'), {max_ms});
        }})
        """
        try:
            res = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=timeout_s + 1.0)
            if isinstance(res, dict):
                return True, f"Browser settled ({res.get('reason')}, {res.get('elapsed_ms')}ms, ready={res.get('ready')})."
            return True, "Browser settled."
        except Exception as exc:
            return False, f"CDP wait_for_settled failed: {exc}"

    def batch_fill_form(
        self,
        fields: List[Dict[str, Any]],
        submit_dom_id: Optional[int] = None,
        window_title: str = "",
    ) -> Tuple[bool, str]:
        """Atomically fill multiple DOM form inputs/selects/checkboxes in one round-trip.

        Each field dict: {'dom_id': int, 'value': str|bool}. Framework-safe (React/Vue/Angular).
        """
        if not fields:
            return False, "No fields supplied to batch_fill_form."
        target = self._pick_target(window_title)
        if target is None:
            # Fallback via sequential type_dom_element when only extension bridge is connected
            if self.extension_connected:
                filled = 0
                for fld in fields:
                    did = int(fld.get("dom_id", 0))
                    val = str(fld.get("value", ""))
                    if did > 0:
                        ok_t, _ = self.type_dom_element(did, val, clear_first=True, press_enter=False, window_title=window_title)
                        if ok_t:
                            filled += 1
                if submit_dom_id:
                    self.click_dom_element(int(submit_dom_id), window_title=window_title)
                return filled > 0, f"Extension batch-filled {filled}/{len(fields)} fields."
            return False, "Browser DOM not connected."

        payload = json.dumps({"fields": fields, "submit_dom_id": submit_dom_id})
        js = f"""
        (() => {{
          const cfg = {payload};
          function findTagged(r, id) {{
            const d = r.querySelector('[data-gemini-dom-id="' + id + '"]');
            if (d) return d;
            for (const e of r.querySelectorAll('*')) {{
              if (e.shadowRoot) {{ const h = findTagged(e.shadowRoot, id); if (h) return h; }}
              if (e.tagName === 'IFRAME') {{ try {{ if (e.contentDocument) {{ const h = findTagged(e.contentDocument, id); if (h) return h; }} }} catch(_) {{}} }}
            }}
            return null;
          }}
          function setNativeValue(el, val) {{
            const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
            const desc = Object.getOwnPropertyDescriptor(proto, 'value');
            if (desc && desc.set) desc.set.call(el, val);
            else el.value = val;
          }}
          const results = [];
          for (const f of cfg.fields) {{
            const el = findTagged(document, Number(f.dom_id));
            if (!el) {{ results.push({{id: f.dom_id, ok: false, err: 'missing'}}); continue; }}
            el.scrollIntoView({{block:'center', inline:'center', behavior:'instant'}});
            el.focus();
            const tag = el.tagName.toLowerCase();
            if (tag === 'select') {{
              const wanted = String(f.value || '').toLowerCase();
              let matched = false;
              for (const opt of el.options) {{
                if (opt.value.toLowerCase() === wanted || opt.text.trim().toLowerCase() === wanted) {{
                  el.value = opt.value; matched = true; break;
                }}
              }}
              el.dispatchEvent(new Event('input', {{bubbles:true}}));
              el.dispatchEvent(new Event('change', {{bubbles:true}}));
              results.push({{id: f.dom_id, ok: matched, tag}});
            }} else if (el.type === 'checkbox' || el.type === 'radio') {{
              const want = Boolean(f.value) && String(f.value).toLowerCase() !== 'false';
              if (el.checked !== want) el.click();
              results.push({{id: f.dom_id, ok: true, checked: el.checked}});
            }} else if (el.isContentEditable) {{
              el.textContent = String(f.value ?? '');
              el.dispatchEvent(new Event('input', {{bubbles:true}}));
              results.push({{id: f.dom_id, ok: true, tag}});
            }} else {{
              setNativeValue(el, String(f.value ?? ''));
              el.dispatchEvent(new Event('input', {{bubbles:true}}));
              el.dispatchEvent(new Event('change', {{bubbles:true}}));
              results.push({{id: f.dom_id, ok: el.value === String(f.value ?? ''), tag}});
            }}
          }}
          let submitted = false;
          if (cfg.submit_dom_id) {{
            const btn = findTagged(document, Number(cfg.submit_dom_id));
            if (btn) {{ btn.click(); submitted = true; }}
          }}
          return {{filled: results.filter(r => r.ok).length, total: results.length, submitted, results}};
        }})()
        """
        try:
            data = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=2.5)
            if not isinstance(data, dict):
                return False, "batch_fill_form returned invalid payload."
            filled = int(data.get("filled", 0))
            total = int(data.get("total", len(fields)))
            sub = " + submitted" if data.get("submitted") else ""
            return filled > 0, f"CDP batch-filled {filled}/{total} fields{sub}."
        except Exception as exc:
            return False, f"CDP batch_fill_form failed: {exc}"

    def extract_structured_content(
        self,
        window_title: str = "",
        max_tables: int = 4,
        max_links: int = 40,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Extract headings, HTML tables (rows), and links cleanly for research/data tasks."""
        target = self._pick_target(window_title)
        if target is None:
            return self.read_page_text(max_chars=3500, window_title=window_title)
        js = f"""
        (() => {{
          const headings = Array.from(document.querySelectorAll('h1,h2,h3'))
            .map(h => ({{tag: h.tagName.toLowerCase(), text: (h.innerText || '').trim().slice(0, 140)}}))
            .filter(h => h.text).slice(0, 20);
          const tables = Array.from(document.querySelectorAll('table')).slice(0, {int(max_tables)}).map(tbl => {{
            const rows = Array.from(tbl.querySelectorAll('tr')).slice(0, 30).map(tr =>
              Array.from(tr.querySelectorAll('th,td')).slice(0, 12).map(c => (c.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 80))
            ).filter(r => r.length > 0);
            return rows;
          }}).filter(t => t.length > 0);
          const links = Array.from(document.querySelectorAll('a[href]')).map(a => ({{
            text: (a.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 80),
            href: a.href
          }})).filter(l => l.text && l.href.startsWith('http')).slice(0, {int(max_links)});
          return {{
            url: location.href,
            title: document.title,
            headings,
            tables,
            links,
            text_excerpt: (document.body?.innerText || '').slice(0, 2000),
          }};
        }})()
        """
        try:
            data = self._eval_js(target["webSocketDebuggerUrl"], js, timeout=2.2)
            return (True, data) if isinstance(data, dict) else (False, {"error": "Empty structured payload."})
        except Exception as exc:
            return False, {"error": f"CDP extract_structured_content failed: {exc}"}

    def list_tabs(self) -> List[Dict[str, str]]:
        """List open Chromium page tabs via CDP."""
        return [
            {
                "id": str(t.get("id", "")),
                "title": str(t.get("title", "")),
                "url": str(t.get("url", "")),
            }
            for t in self._list_targets()
        ]

    def switch_tab(self, query: str) -> Tuple[bool, str]:
        """Bring the first open Chromium tab whose title or URL matches query to the front."""
        q = (query or "").strip().lower()
        if not q:
            return False, "Missing tab query."
        for t in self._list_targets():
            title = str(t.get("title", ""))
            url = str(t.get("url", ""))
            if q in title.lower() or q in url.lower():
                ws_url = t.get("webSocketDebuggerUrl")
                if not ws_url:
                    continue
                try:
                    with _LocalCDPWebSocket(ws_url, timeout=1.5) as ws:
                        ws.call("Page.bringToFront")
                    return True, f"Switched to tab '{title}' ({url})."
                except Exception as exc:
                    return False, f"CDP switch_tab failed: {exc}"
        return False, f"No open browser tab matching '{query}'."

    def new_tab(self, url: str = "about:blank") -> Tuple[bool, str]:
        """Open a new Chromium tab at url via CDP."""
        clean_url = (url or "about:blank").strip()
        if clean_url and clean_url != "about:blank" and not clean_url.startswith(("http://", "https://", "file://", "chrome://")):
            clean_url = "https://" + clean_url
        targets = self._list_targets()
        if targets and targets[0].get("webSocketDebuggerUrl"):
            try:
                with _LocalCDPWebSocket(targets[0]["webSocketDebuggerUrl"], timeout=2.0) as ws:
                    ws.call("Target.createTarget", {"url": clean_url})
                return True, f"Opened new browser tab at {clean_url}."
            except Exception as exc:
                logger.debug("Target.createTarget failed (%s), falling back to /json/new.", exc)
        try:
            encoded = urllib.parse.quote(clean_url, safe=":/?&=%#")
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/json/new?{encoded}", method="PUT")
            with urllib.request.urlopen(req, timeout=1.5):
                return True, f"Opened new browser tab at {clean_url}."
        except Exception as exc:
            return False, f"CDP new_tab failed: {exc}"

    def ensure_cdp_browser(self, initial_url: str = "", timeout_s: float = 8.0) -> Tuple[bool, str]:
        """Ensure a Chromium browser is listening on CDP port; launch detached CDP_Profile if needed."""
        self._offline_until = 0.0
        if self._list_targets():
            if initial_url:
                self.new_tab(initial_url)
            return True, f"Already connected to Chrome CDP on port {self.port}."

        import subprocess

        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        candidates = [
            (os.path.join(prog_files, "Google", "Chrome", "Application", "chrome.exe"), os.path.join(local_app, "Google", "Chrome", "CDP_Profile")),
            (os.path.join(prog_x86, "Google", "Chrome", "Application", "chrome.exe"), os.path.join(local_app, "Google", "Chrome", "CDP_Profile")),
            (os.path.join(prog_x86, "Microsoft", "Edge", "Application", "msedge.exe"), os.path.join(local_app, "Microsoft", "Edge", "CDP_Profile")),
        ]
        exe_path, profile_dir = "", ""
        for exe, prof in candidates:
            if exe and os.path.exists(exe):
                exe_path, profile_dir = exe, prof
                break
        if not exe_path:
            return False, "Could not locate Chrome or Edge executable for CDP launch."

        cmd = [
            exe_path,
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if initial_url:
            cmd.append(initial_url)

        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        try:
            subprocess.Popen(cmd, creationflags=flags, close_fds=True)
        except Exception as exc:
            return False, f"Failed to spawn CDP browser: {exc}"

        deadline = time.monotonic() + max(2.0, float(timeout_s))
        while time.monotonic() < deadline:
            self._offline_until = 0.0
            targets = self._list_targets()
            if targets:
                return True, f"Launched & attached Chrome CDP on port {self.port} ({len(targets)} page target(s))."
            time.sleep(0.35)
        return False, f"Spawned {os.path.basename(exe_path)} but CDP port {self.port} did not respond within {timeout_s:.1f}s."
