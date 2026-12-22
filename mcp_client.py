"""v19: Zero-Dependency Stdio MCP Client Hub (connects to Playwright MCP, Chrome DevTools MCP, Desktop Commander, Screenpipe)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class StdioMCPConnection:
    """JSON-RPC 2.0 stdio client for a single local MCP server subprocess."""

    def __init__(self, name: str, command: str, args: List[str], env: Optional[Dict[str, str]] = None) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env or {}
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._req_id = 0
        self.tools: List[Dict[str, Any]] = []

    def start(self, timeout_sec: float = 10.0) -> Tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True, "Already running"
            try:
                child_env = dict(os.environ)
                child_env.update(self.env)
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                self._proc = subprocess.Popen(
                    [self.command, *self.args],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=child_env,
                    creationflags=creationflags,
                )
                init_resp = self._rpc_locked(
                    "initialize",
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "win_live_computer_use", "version": "19.0"},
                    },
                )
                if "error" in init_resp:
                    return False, str(init_resp["error"])
                self._notify_locked("notifications/initialized", {})
                tools_resp = self._rpc_locked("tools/list", {})
                self.tools = list((tools_resp.get("result") or {}).get("tools") or [])
                return True, f"Connected to MCP '{self.name}' ({len(self.tools)} tools)."
            except Exception as exc:
                self.stop()
                return False, f"Failed starting MCP '{self.name}': {exc}"

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=1.0)
            except Exception:
                pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _notify_locked(self, method: str, params: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _rpc_locked(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError(f"MCP '{self.name}' is not running.")
        self._req_id += 1
        rid = self._req_id
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        for _ in range(50):
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP '{self.name}' closed stdout unexpectedly.")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == rid:
                return msg
        raise RuntimeError(f"MCP '{self.name}' did not reply to id={rid}.")

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                ok, err = self.start()
                if not ok:
                    return False, err
            try:
                resp = self._rpc_locked("tools/call", {"name": tool_name, "arguments": arguments})
                if "error" in resp:
                    return False, str(resp["error"])
                res = resp.get("result") or {}
                content = res.get("content") or []
                texts = [str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("text")]
                out = "\n".join(texts).strip() or json.dumps(res, ensure_ascii=False)[:2000]
                return not bool(res.get("isError", False)), out[:4000]
            except Exception as exc:
                return False, f"MCP call error ({self.name}.{tool_name}): {exc}"


class MCPClientHub:
    """Manages optional external open-source MCP servers configured in mcp_servers.json."""

    def __init__(self, config_path: str = "mcp_servers.json") -> None:
        self.config_path = Path(config_path)
        self.servers: Dict[str, StdioMCPConnection] = {}
        self._load_config()

    def _load_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            entries = raw.get("mcpServers") if isinstance(raw, dict) else {}
            if not isinstance(entries, dict):
                return
            for name, cfg in entries.items():
                if not isinstance(cfg, dict) or cfg.get("enabled") is False:
                    continue
                cmd = str(cfg.get("command", "")).strip()
                args = [str(a) for a in (cfg.get("args") or [])]
                env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
                if cmd:
                    self.servers[str(name)] = StdioMCPConnection(str(name), cmd, args, env)
        except Exception as exc:
            logger.debug("Could not parse %s: %s", self.config_path, exc)

    def list_all_tools(self) -> Dict[str, Any]:
        if not self.servers:
            return {
                "configured_servers": [],
                "hint": "Copy mcp_servers.example.json to mcp_servers.json and enable Playwright, Chrome DevTools, or Desktop Commander MCP.",
            }
        out: Dict[str, Any] = {}
        for name, conn in self.servers.items():
            if not conn.tools:
                ok, msg = conn.start()
                if not ok:
                    out[name] = {"status": "ERROR", "error": msg}
                    continue
            out[name] = [
                {"name": t.get("name", ""), "description": str(t.get("description", ""))[:100]}
                for t in conn.tools[:40]
            ]
        return {"configured_servers": list(self.servers.keys()), "tools": out}

    def call_tool(self, server: str, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        conn = self.servers.get(server)
        if conn is None:
            return False, f"MCP server '{server}' not configured. Available: {list(self.servers.keys())}"
        return conn.call_tool(tool_name, arguments)

    def close_all(self) -> None:
        for conn in self.servers.values():
            conn.stop()
