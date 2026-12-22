"""Zero-dependency Model Context Protocol (MCP) stdio server for win_live_computer_use (v21).

Exposes live Windows vision (screenshots + ruled 0..1000 cyan grid crops), compact @dN/@eN
accessibility refs, Browser CDP/DOM automation, native Windows UIA patterns, Office/Explorer
COM tools, universal viewport navigation, and guarded mouse/keyboard control to Antigravity
(Gemini Neon, etc.), Claude Code, Cursor, or Codex CLI.

Start with: `python main.py --mcp`
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from decisions_model import HybridDecisionsModel
from office_com import execute_office_action
from schemas import ActionType, Decision, LiveObservation, SafetyTier
from visual_grounder import (
    compute_viewport_pan_drag,
    compute_visual_region_diff,
    render_ruled_crop_jpeg,
)
from win_bridge import WindowsBridge

logger = logging.getLogger(__name__)

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "desktop_observe",
        "description": (
            "Observe the live Windows screen: returns active window, modal dialog, browser URL, "
            "open windows, compact @dN/@eN interactive refs, AND optionally the live JPEG screenshot "
            "(or a 960px ruled 0..1000 cyan grid crop of any region_box=[x1,y1,x2,y2])."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_screenshot": {"type": "boolean", "default": True},
                "ruled_grid": {"type": "boolean", "default": False},
                "region_box": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional [x1, y1, x2, y2] in 0..1000 normalized screen coordinates to crop & magnify with a 0..1000 cyan grid.",
                },
                "compact": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "desktop_click",
        "description": (
            "Click, double-click, right-click, or hover a Windows UIA control by element_id/label or "
            "normalized 0..1000 coordinates (guarded by DecisionsModel + titlebar Close/Fermer safety gate). "
            "Returns objective post-action visual diff telemetry."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "element_id": {"type": "integer"},
                "label": {"type": "string"},
                "x_norm": {"type": "integer"},
                "y_norm": {"type": "integer"},
                "click_type": {"type": "string", "enum": ["click", "double_click", "right_click", "move"], "default": "click"},
            },
            "required": ["label"],
        },
    },
    {
        "name": "desktop_drag",
        "description": "Drag mouse from normalized (x_norm, y_norm) to (to_x_norm, to_y_norm) in 0..1000 screen space.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x_norm": {"type": "integer"},
                "y_norm": {"type": "integer"},
                "to_x_norm": {"type": "integer"},
                "to_y_norm": {"type": "integer"},
            },
            "required": ["x_norm", "y_norm", "to_x_norm", "to_y_norm"],
        },
    },
    {
        "name": "desktop_scroll",
        "description": "Scroll mouse wheel at optional (x_norm, y_norm). Positive scroll_delta scrolls up / zooms in; negative scrolls down / zooms out.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scroll_delta": {"type": "integer", "default": -450},
                "x_norm": {"type": "integer"},
                "y_norm": {"type": "integer"},
            },
            "required": ["scroll_delta"],
        },
    },
    {
        "name": "desktop_type",
        "description": "Type or Unicode-paste text into the focused field or editable UIA control (guarded by DecisionsModel safety gate).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "element_id": {"type": "integer"},
                "label": {"type": "string"},
                "press_enter": {"type": "boolean"},
                "clear_first": {"type": "boolean"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "desktop_hotkey",
        "description": "Press a keyboard shortcut (e.g. ['ctrl', 'c'], ['esc'], ['up']) using Win32 SendInput. Destructive close hotkeys (Alt+F4, Ctrl+Shift+W, Ctrl+Q) are safety-blocked.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "keys": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["keys"],
        },
    },
    {
        "name": "desktop_window",
        "description": "Deterministic OS window management: launch_app, focus_window, minimize_window, maximize_window, or wait_settled.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["launch_app", "focus_window", "minimize_window", "maximize_window", "wait_settled"]},
                "target": {"type": "string", "description": "App/URL for launch_app or window title fragment for focus/minimize/maximize."},
            },
            "required": ["op"],
        },
    },
    {
        "name": "desktop_uia_pattern",
        "description": "Execute a native Windows UIA COM Control Pattern (auto, invoke, set_value, toggle, select, expand, collapse, scroll_down, scroll_up) directly on an element without fragile mouse clicks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "element_id": {"type": "integer"},
                "pattern": {"type": "string", "enum": ["auto", "invoke", "set_value", "toggle", "select", "expand", "collapse", "scroll_down", "scroll_up"], "default": "auto"},
                "value": {"type": "string"},
                "x_norm": {"type": "integer"},
                "y_norm": {"type": "integer"},
            },
        },
    },
    {
        "name": "desktop_office",
        "description": "Deterministic Windows Office & File Explorer COM/file tool: explorer_folder, excel_read, excel_write, word_read, word_append.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["explorer_folder", "excel_read", "excel_write", "word_read", "word_append"]},
                "payload_json": {"type": "string", "description": "JSON params, e.g. '{\"range\":\"A1:F20\"}' or '{\"A1\":\"Title\",\"B2\":42}' or '{\"text\":\"Hello\"}'."},
                "file_path": {"type": "string"},
            },
            "required": ["operation"],
        },
    },
    {
        "name": "desktop_viewport_nav",
        "description": "Universal compass pan and/or zoom inside ANY canvas, map, Figma/Miro board, PDF, or spreadsheet viewport.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pan_dir": {"type": "string", "description": "Compass direction to move the VIEW toward: north, south, east, west, northeast, northwest, southeast, southwest."},
                "zoom_ticks": {"type": "integer", "description": "+1..+5 zoom in, -1..-5 zoom out, 0=pan only."},
                "region_box": {"type": "array", "items": {"type": "integer"}, "description": "Optional [x1,y1,x2,y2] 0..1000 viewport bounds."},
                "x_norm": {"type": "integer"},
                "y_norm": {"type": "integer"},
            },
        },
    },
    {
        "name": "desktop_paste_image",
        "description": "Copy a local image file to the Windows clipboard as native CF_DIB and paste it onto the active canvas via Ctrl+V.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "desktop_game_step",
        "description": (
            "Real-time 3D/game composite step: relative mouse look (look_dx, look_dy for pointer-locked cameras), "
            "held movement key (move_key='w'|'a'|'s'|'d' for duration_ms), optional jump (space), "
            "hotbar slot (1..9), and left/right click (mine/place block), returning visual_diff + updated screenshot."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "look_dx": {"type": "integer", "default": 0},
                "look_dy": {"type": "integer", "default": 0},
                "move_key": {"type": "string", "default": ""},
                "duration_ms": {"type": "integer", "default": 450},
                "jump": {"type": "boolean", "default": False},
                "click_button": {"type": "string", "enum": ["", "left", "right"], "default": ""},
                "slot": {"type": "integer", "default": 0},
                "include_screenshot": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "desktop_run_autonomous",
        "description": (
            "Hand off a high-level goal directly to the fast local Decision 2 + 60Hz MotorDaemon engine "
            "(zero slow cloud round-trips per step!). "
            "Use mode='realtime_3d' for continuous 3D/action games (Minecraft, FPS, driving) — starts in background "
            "so you can live-steer with desktop_steer_autonomous and stop with desktop_stop_autonomous. "
            "Use mode='desktop_auto' for fast discrete multi-step desktop/browser tasks via Decision2Driver."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "High-level goal (e.g. 'Explore Minecraft Classic, chop wood, and build a shelter')."},
                "mode": {"type": "string", "enum": ["realtime_3d", "desktop_auto"], "default": "realtime_3d"},
                "max_steps": {"type": "integer", "default": 20, "description": "Step cap for mode='desktop_auto'."},
                "max_minutes": {"type": "number", "default": 5.0, "description": "Time cap in minutes for mode='realtime_3d'."},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "desktop_steer_autonomous",
        "description": "Live-steer a running realtime_3d autonomous loop without pausing it (e.g. 'turn left and climb the hill').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {"type": "string"},
            },
            "required": ["instruction"],
        },
    },
    {
        "name": "desktop_stop_autonomous",
        "description": "Immediately stop any running autonomous Decision 2 + 60Hz MotorDaemon loop and release all held keys.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "default": "Stopped by user"},
            },
        },
    },
    {
        "name": "desktop_plan_mission",
        "description": (
            "Create, inspect, or resume a persistent arbitrary-horizon HorizonKernel mission "
            "(recursive Goal Tree + MissionBlackboard + Regime Routing + Human Boundary Resume) "
            "for complex multi-stage projects like launching an e-commerce store or multi-app builds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["create", "load", "resume"], "default": "create"},
                "goal": {"type": "string", "description": "Overarching mission goal (for op='create')."},
                "mission_id": {"type": "string", "description": "Existing mission ID (for op='load' or 'resume')."},
                "human_note": {"type": "string", "description": "Optional note when resuming after login/CAPTCHA/payment."},
            },
            "required": ["op"],
        },
    },
    {
        "name": "browser_dom_action",
        "description": (
            "Run a direct Chrome Extension / CDP DOM action without moving the mouse: "
            "ensure_cdp, ax_snapshot, read_page, read_structured, click_dom, type_dom, batch_fill, navigate, wait_settled, list_tabs, switch_tab, new_tab."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "enum": [
                        "ensure_cdp",
                        "ax_snapshot",
                        "click_dom",
                        "type_dom",
                        "batch_fill",
                        "navigate",
                        "read_page",
                        "read_structured",
                        "wait_settled",
                        "list_tabs",
                        "switch_tab",
                        "new_tab",
                    ],
                },
                "dom_id": {"type": "integer"},
                "text": {"type": "string"},
                "url": {"type": "string"},
                "press_enter": {"type": "boolean"},
                "fields": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "For cmd='batch_fill': list of {'dom_id': int, 'value': str|bool}.",
                },
                "submit_dom_id": {"type": "integer"},
            },
            "required": ["cmd"],
        },
    },
]


class DesktopMCPServer:
    """Spec-compliant JSON-RPC 2.0 MCP stdio server with live multimodal screenshot + ruled grid support."""

    def __init__(self, bridge: WindowsBridge, decisions: Optional[HybridDecisionsModel] = None) -> None:
        self.bridge = bridge
        self.decisions = decisions or HybridDecisionsModel(trajectory_log_dir=None)
        self._rt_loop: Any = None
        self._rt_thread: Any = None
        self._rt_ctrl: Any = None

    def _ensure_rt_loop(self) -> Any:
        import asyncio
        import threading

        if self._rt_loop is not None and self._rt_thread is not None and self._rt_thread.is_alive():
            return self._rt_loop
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        t = threading.Thread(target=_runner, name="mcp-realtime-loop", daemon=True)
        t.start()
        ready.wait(timeout=2.0)
        self._rt_loop = loop
        self._rt_thread = t
        return loop

    def handle_jsonrpc(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "win_live_computer_use", "version": "21.0.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            payload, img_jpeg = self._dispatch_tool(tool_name, args)
            content: List[Dict[str, Any]] = [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
            ]
            if img_jpeg:
                content.append(
                    {
                        "type": "image",
                        "data": base64.b64encode(img_jpeg).decode("ascii"),
                        "mimeType": "image/jpeg",
                    }
                )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": content,
                    "isError": payload.get("status") in {"ERROR", "BLOCKED", "BLOCKED_SAFETY"},
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _visual_diff_after(self, prev_img: Optional[bytes]) -> str:
        try:
            time.sleep(0.18)
            nxt, _ = self.bridge.capture_snapshot(False)
            nxt_img = nxt.clean_jpeg_bytes or nxt.som_jpeg_bytes
            return compute_visual_region_diff(prev_img, nxt_img).summary()
        except Exception:
            return ""

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[bytes]]:
        if name == "desktop_plan_mission":
            from horizon_kernel import HorizonKernel

            op = str(args.get("op", "create")).strip().lower()
            hk = HorizonKernel(allow_remote_planner=bool(self._api_key))
            if op == "create":
                g = str(args.get("goal", "")).strip()
                if not g:
                    return {"status": "ERROR", "message": "Missing goal for desktop_plan_mission(op='create')."}, None
                m = hk.create_mission(goal=g)
                return {"status": "MISSION_CREATED", "mission_id": m.mission_id, "mission": m.model_dump()}, None
            mid = str(args.get("mission_id", "")).strip()
            if not mid:
                return {"status": "ERROR", "message": "Missing mission_id."}, None
            if op == "resume":
                m = hk.resume_mission(mid, human_note=str(args.get("human_note", "")))
            else:
                m = hk.load_mission(mid)
            if m is None:
                return {"status": "NOT_FOUND", "message": f"Mission '{mid}' not found."}, None
            return {"status": "OK", "mission_id": m.mission_id, "mission": m.model_dump()}, None

        snap, _ = self.bridge.capture_snapshot()
        prev_img = snap.clean_jpeg_bytes or snap.som_jpeg_bytes

        if name == "desktop_observe":
            include_img = bool(args.get("include_screenshot", True))
            ruled_grid = bool(args.get("ruled_grid", False))
            region_raw = args.get("region_box")
            use_compact = bool(args.get("compact", True))
            out_img: Optional[bytes] = None
            crop_note = ""
            if include_img and prev_img:
                if isinstance(region_raw, list) and len(region_raw) == 4:
                    bx = [max(0, min(1000, int(v))) for v in region_raw]
                    if bx[2] > bx[0] + 15 and bx[3] > bx[1] + 15:
                        out_img, _ = render_ruled_crop_jpeg(prev_img, box_norm=(bx[0], bx[1], bx[2], bx[3]), target_width=960, grid_step=100)
                        crop_note = f"Ruled 0..1000 crop of region {bx}"
                elif ruled_grid:
                    out_img, _ = render_ruled_crop_jpeg(prev_img, box_norm=(0, 0, 1000, 1000), target_width=960, grid_step=100)
                    crop_note = "Full-screen 0..1000 ruled cyan grid"
                else:
                    out_img = snap.som_jpeg_bytes or prev_img
            payload: Dict[str, Any] = {
                "status": "OK",
                "active_window": snap.window_title,
                "modal_dialog": getattr(snap, "modal_dialog_title", "") or "",
                "surface": snap.surface_kind,
                "browser_url": snap.browser_url,
                "open_windows": [w.title[:50] for w in (snap.open_windows or [])[:12]],
                "elements": snap.compact_ref_tree(limit=65) if use_compact else snap.compact_element_table(),
            }
            if crop_note:
                payload["image_note"] = crop_note
            return payload, out_img

        if name == "desktop_office":
            ok, msg = execute_office_action(
                str(args.get("operation", "")),
                payload_json=str(args.get("payload_json", "")),
                file_path=str(args.get("file_path", "")),
            )
            st = "BLOCKED" if "BLOCKED" in msg else ("OK" if ok else "ERROR")
            return {"status": st, "message": msg}, None

        if name == "desktop_uia_pattern":
            if not hasattr(self.bridge, "invoke_uia_pattern"):
                return {"status": "ERROR", "message": "Bridge does not support invoke_uia_pattern."}, None
            el_id = int(args["element_id"]) if args.get("element_id") is not None else None
            xn = int(args["x_norm"]) if args.get("x_norm") is not None else None
            yn = int(args["y_norm"]) if args.get("y_norm") is not None else None
            ok, msg = self.bridge.invoke_uia_pattern(
                element_id=el_id,
                snapshot=snap,
                pattern=str(args.get("pattern", "auto")),
                value=str(args["value"]) if args.get("value") is not None else None,
                x_norm=xn,
                y_norm=yn,
            )
            st = "BLOCKED_SAFETY" if "BLOCKED_SAFETY" in msg else ("EXECUTED" if ok else "ERROR")
            return {"status": st, "message": msg, "visual_diff": self._visual_diff_after(prev_img) if ok else ""}, None

        if name == "desktop_paste_image":
            fp = str(args.get("file_path", "")).strip()
            if not fp or not hasattr(self.bridge, "paste_image_file"):
                return {"status": "ERROR", "message": "Missing file_path or bridge lacks paste_image_file."}, None
            ok, msg = self.bridge.paste_image_file(fp)
            return {"status": "EXECUTED" if ok else "ERROR", "message": msg, "visual_diff": self._visual_diff_after(prev_img) if ok else ""}, None

        if name == "desktop_game_step":
            from win_input import default_sender, MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP

            sender = getattr(self.bridge, "_input_sender", default_sender)
            sender.modifier_guard()
            notes_g: List[str] = []
            slot = int(args.get("slot") or 0)
            if 1 <= slot <= 9:
                sender.press_key(str(slot))
                time.sleep(0.03)
                sender.release_key(str(slot))
                notes_g.append(f"slot={slot}")
            ldx = int(args.get("look_dx") or 0)
            ldy = int(args.get("look_dy") or 0)
            if (ldx or ldy) and hasattr(sender, "_send_mouse_input"):
                steps_m = max(1, min(12, max(abs(ldx), abs(ldy)) // 25))
                sx_step = int(round(ldx / steps_m))
                sy_step = int(round(ldy / steps_m))
                for _ in range(steps_m):
                    sender._send_mouse_input(MOUSEEVENTF_MOVE, dx=sx_step, dy=sy_step)
                    time.sleep(0.015)
                notes_g.append(f"look=({ldx},{ldy})")
            mkey = str(args.get("move_key") or "").strip().lower()
            dur_s = max(0.05, min(3.0, int(args.get("duration_ms") or 450) / 1000.0))
            do_jump = bool(args.get("jump", False))
            if mkey:
                sender.press_key(mkey)
                if do_jump:
                    time.sleep(0.06)
                    sender.press_key("space")
                    time.sleep(0.08)
                    sender.release_key("space")
                    time.sleep(max(0.04, dur_s - 0.14))
                else:
                    time.sleep(dur_s)
                sender.release_key(mkey)
                notes_g.append(f"move={mkey}({int(dur_s*1000)}ms)" + ("+jump" if do_jump else ""))
            elif do_jump:
                sender.press_key("space")
                time.sleep(0.10)
                sender.release_key("space")
                notes_g.append("jump")
            cbtn = str(args.get("click_button") or "").strip().lower()
            if cbtn == "left" and hasattr(sender, "_send_mouse_input"):
                sender._send_mouse_input(MOUSEEVENTF_LEFTDOWN)
                time.sleep(0.06)
                sender._send_mouse_input(MOUSEEVENTF_LEFTUP)
                notes_g.append("mine(left)")
            elif cbtn == "right" and hasattr(sender, "_send_mouse_input"):
                sender._send_mouse_input(MOUSEEVENTF_RIGHTDOWN)
                time.sleep(0.06)
                sender._send_mouse_input(MOUSEEVENTF_RIGHTUP)
                notes_g.append("place(right)")
            time.sleep(0.10)
            nxt, _ = self.bridge.capture_snapshot(False)
            nxt_img = nxt.clean_jpeg_bytes or nxt.som_jpeg_bytes
            vdiff = compute_visual_region_diff(prev_img, nxt_img).summary()
            out_img = nxt_img if bool(args.get("include_screenshot", True)) else None
            return {"status": "EXECUTED", "message": ", ".join(notes_g) or "noop", "visual_diff": vdiff}, out_img

        if name == "desktop_run_autonomous":
            import asyncio
            from config import AppConfig

            goal = str(args.get("goal", "")).strip()
            mode = str(args.get("mode", "realtime_3d")).strip().lower()
            if not goal:
                return {"status": "ERROR", "message": "Missing goal for desktop_run_autonomous."}, None
            cfg = AppConfig.from_env()
            if not cfg.api_key:
                return {"status": "ERROR", "message": "GEMINI_API_KEY not set in .env for Decision 2 autonomous engine."}, None

            if mode == "desktop_auto":
                from decision2_driver import Decision2Driver
                from safety_gate import RunControl, ask_user_dialog

                max_steps = max(2, min(40, int(args.get("max_steps") or 20)))
                drv = Decision2Driver(
                    bridge=self.bridge,
                    api_key=cfg.api_key,
                    api_keys=list(getattr(cfg, "api_keys", ()) or ()),
                    decision2_model=cfg.decision2_model,
                    escalation_model=cfg.planner_model,
                    max_steps=max_steps,
                    trajectory_log_dir=cfg.trajectory_log_dir,
                    omniparser_url=cfg.omniparser_url,
                    local_grounder_url=cfg.local_grounder_url,
                    local_grounder_model=cfg.local_grounder_model,
                    openrouter_api_key=cfg.openrouter_api_key,
                    openrouter_vision_model=cfg.openrouter_vision_model,
                    confirm_action=ask_user_dialog,
                )
                drv.bridge.ask_level = "careful"  # the request comes from another program, not from the person
                try:
                    with RunControl(self.bridge) as ctl:
                        res = drv.run_goal(goal, stop_check=ctl.should_stop, pause_check=ctl.should_pause)
                finally:
                    drv.close()
                return {
                    "status": "DONE" if res.done else "INCOMPLETE",
                    "end_reason": res.end_reason,
                    "reason": res.reason,
                    "steps": res.steps,
                    "elapsed_sec": res.elapsed_sec,
                    "recent_steps": [
                        f"S{s.step}[{s.source}]: {s.action} {s.target} ok={s.ok} chg={s.state_changed}"
                        for s in res.history[-8:]
                    ],
                }, None

            # mode == "realtime_3d": launch continuous Decision 2 + 60Hz MotorDaemon in background asyncio thread!
            from decision2_client import Decision2Client
            from motor_controller import ContinuousMotorDaemon
            from realtime_loop import RealtimeAutonomousController

            loop = self._ensure_rt_loop()
            if self._rt_ctrl is None:
                d2 = Decision2Client(api_key=cfg.api_key, model=cfg.decision2_model, timeout_sec=6.0)
                motor = ContinuousMotorDaemon()
                self._rt_ctrl = RealtimeAutonomousController(
                    bridge=self.bridge,
                    decision2=d2,
                    motor=motor,
                    human_guard=getattr(self.bridge, "human_guard", None),
                    manager_api_key=cfg.api_key,
                )
            max_min = max(0.2, min(30.0, float(args.get("max_minutes") or 5.0)))

            async def _start_coro() -> Dict[str, Any]:
                return self._rt_ctrl.start(goal=goal, mode="realtime_3d", max_minutes=max_min)

            fut = asyncio.run_coroutine_threadsafe(_start_coro(), loop)
            res_rt = fut.result(timeout=5.0)
            return res_rt, None

        if name == "desktop_steer_autonomous":
            import asyncio

            instr = str(args.get("instruction", "")).strip()
            if self._rt_ctrl is None or not self._rt_ctrl.is_running:
                return {"status": "ERROR", "message": "No realtime_3d autonomous loop is currently running."}, None

            async def _steer_coro() -> Dict[str, Any]:
                return self._rt_ctrl.steer(instr)

            fut = asyncio.run_coroutine_threadsafe(_steer_coro(), self._rt_loop)
            return fut.result(timeout=3.0), None

        if name == "desktop_stop_autonomous":
            import asyncio

            reason = str(args.get("reason", "Stopped by user")).strip()
            if self._rt_ctrl is None:
                return {"status": "OK", "message": "No autonomous loop was running."}, None

            async def _stop_coro() -> Dict[str, Any]:
                return self._rt_ctrl.stop(reason=reason)

            fut = asyncio.run_coroutine_threadsafe(_stop_coro(), self._rt_loop)
            return fut.result(timeout=3.0), None

        if name == "desktop_window":
            op = str(args.get("op", "")).strip().lower()
            tgt = str(args.get("target", "")).strip()
            if op == "wait_settled":
                if hasattr(self.bridge, "wait_until_settled"):
                    ok, msg = self.bridge.wait_until_settled(max_wait_s=1.5)
                    return {"status": "OK" if ok else "ERROR", "message": msg}, None
                time.sleep(0.4)
                return {"status": "OK", "message": "Waited 400ms."}, None
            op_map = {
                "launch_app": ActionType.LAUNCH_APP,
                "focus_window": ActionType.FOCUS_WINDOW,
                "minimize_window": ActionType.MINIMIZE_WINDOW,
                "maximize_window": ActionType.MAXIMIZE_WINDOW,
            }
            at = op_map.get(op)
            if at is None:
                return {"status": "ERROR", "message": f"Unsupported desktop_window op: {op}"}, None
            dec = Decision(
                action=at,
                app_or_url=tgt if at == ActionType.LAUNCH_APP else None,
                window_title_query=tgt if at != ActionType.LAUNCH_APP else None,
                target_label=tgt or op,
                safety_tier=SafetyTier.SAFE,
                reason=f"MCP {op} {tgt}",
            )
            ok, msg = self.bridge.execute(dec, snap)
            return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None

        if name == "desktop_viewport_nav":
            box = (0, 0, 1000, 1000)
            rb = args.get("region_box")
            if isinstance(rb, list) and len(rb) == 4:
                bx = [max(0, min(1000, int(v))) for v in rb]
                if bx[2] > bx[0] + 40 and bx[3] > bx[1] + 40:
                    box = (bx[0], bx[1], bx[2], bx[3])
            notes: List[str] = []
            ok_all = True
            zt = int(args.get("zoom_ticks") or 0)
            if zt:
                zx = int(args["x_norm"]) if args.get("x_norm") is not None else (box[0] + box[2]) // 2
                zy = int(args["y_norm"]) if args.get("y_norm") is not None else (box[1] + box[3]) // 2
                delta = 420 if zt > 0 else -420
                self.bridge.execute(Decision(action=ActionType.MOVE, x_norm=zx, y_norm=zy, safety_tier=SafetyTier.SAFE, reason="MCP viewport hover"), snap)
                for _ in range(min(5, abs(zt))):
                    ok_z, _ = self.bridge.execute(Decision(action=ActionType.SCROLL, x_norm=zx, y_norm=zy, scroll_delta=delta, safety_tier=SafetyTier.SAFE, reason="MCP viewport zoom"), snap)
                    ok_all = ok_all and ok_z
                    time.sleep(0.12)
                notes.append(f"zoom({zt})@({zx},{zy})")
            pdir = str(args.get("pan_dir") or "").strip()
            if pdir:
                px1, py1, px2, py2 = compute_viewport_pan_drag(box, pdir)
                ok_p, _ = self.bridge.execute(
                    Decision(action=ActionType.DRAG, x_norm=px1, y_norm=py1, drag_to_x_norm=px2, drag_to_y_norm=py2, safety_tier=SafetyTier.SAFE, reason=f"MCP pan {pdir}"),
                    snap,
                )
                ok_all = ok_all and ok_p
                notes.append(f"pan_{pdir}({px1},{py1})->({px2},{py2})")
            if not notes:
                return {"status": "ERROR", "message": "Provide pan_dir and/or non-zero zoom_ticks."}, None
            return {"status": "EXECUTED" if ok_all else "ERROR", "message": "; ".join(notes), "visual_diff": self._visual_diff_after(prev_img)}, None

        if name == "desktop_drag":
            dec = Decision(
                action=ActionType.DRAG,
                x_norm=int(args["x_norm"]),
                y_norm=int(args["y_norm"]),
                drag_to_x_norm=int(args["to_x_norm"]),
                drag_to_y_norm=int(args["to_y_norm"]),
                safety_tier=SafetyTier.SAFE,
                reason="MCP drag",
            )
            ok, msg = self.bridge.execute(dec, snap)
            return {"status": "EXECUTED" if ok else "ERROR", "message": msg, "visual_diff": self._visual_diff_after(prev_img) if ok else ""}, None

        if name == "desktop_scroll":
            dec = Decision(
                action=ActionType.SCROLL,
                scroll_delta=int(args.get("scroll_delta", -450)),
                x_norm=int(args["x_norm"]) if args.get("x_norm") is not None else None,
                y_norm=int(args["y_norm"]) if args.get("y_norm") is not None else None,
                safety_tier=SafetyTier.SAFE,
                reason="MCP scroll",
            )
            ok, msg = self.bridge.execute(dec, snap)
            return {"status": "EXECUTED" if ok else "ERROR", "message": msg, "visual_diff": self._visual_diff_after(prev_img) if ok else ""}, None

        if name == "browser_dom_action":
            dom = getattr(self.bridge, "browser_dom", None)
            if dom is None:
                return {"status": "ERROR", "message": "Browser DOM bridge disabled."}, None
            cmd = str(args.get("cmd", ""))
            if cmd == "ensure_cdp":
                ok, msg = dom.ensure_cdp_browser(initial_url=str(args.get("url") or ""))
                return {"status": "OK" if ok else "ERROR", "message": msg, "tabs": dom.list_tabs() if ok else []}, None
            if cmd == "ax_snapshot":
                url, txt, nodes = dom.extract_accessibility_snapshot(snap.window_title)
                return {"status": "OK", "url": url, "count": len(nodes), "tree": txt}, None
            if cmd == "read_page":
                ok, data = dom.read_page_text(3500, snap.window_title)
                return {"status": "OK" if ok else "ERROR", **data}, None
            if cmd == "read_structured":
                ok, data = dom.extract_structured_content(window_title=snap.window_title)
                return {"status": "OK" if ok else "ERROR", **data}, None
            if cmd == "navigate":
                ok, msg = dom.navigate(str(args.get("url", "")), snap.window_title)
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            if cmd == "wait_settled":
                ok, msg = dom.wait_for_settled(snap.window_title)
                return {"status": "OK" if ok else "ERROR", "message": msg}, None
            if cmd == "click_dom":
                ok, msg = dom.click_dom_element(int(args.get("dom_id", 0)), snap.window_title)
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            if cmd == "type_dom":
                ok, msg = dom.type_dom_element(
                    int(args.get("dom_id", 0)),
                    str(args.get("text", "")),
                    True,
                    bool(args.get("press_enter", False)),
                    snap.window_title,
                )
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            if cmd == "batch_fill":
                flds = list(args.get("fields") or [])
                sub_id = int(args["submit_dom_id"]) if args.get("submit_dom_id") is not None else None
                ok, msg = dom.batch_fill_form(flds, submit_dom_id=sub_id, window_title=snap.window_title)
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            if cmd == "list_tabs":
                return {"status": "OK", "tabs": dom.list_tabs()}, None
            if cmd == "switch_tab":
                ok, msg = dom.switch_tab(str(args.get("text") or args.get("url") or ""))
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            if cmd == "new_tab":
                ok, msg = dom.new_tab(str(args.get("url") or "about:blank"))
                return {"status": "EXECUTED" if ok else "ERROR", "message": msg}, None
            return {"status": "ERROR", "message": f"Unsupported browser_dom_action cmd: {cmd}"}, None

        # Route OS input actions through DecisionsModel safety gate (MCP CANNOT bypass CONFIRM or BLOCK!)
        if name == "desktop_click":
            el_id = args.get("element_id")
            ctype = str(args.get("click_type", "click")).strip().lower()
            act_map = {
                "click": ActionType.CLICK,
                "double_click": ActionType.DOUBLE_CLICK,
                "right_click": ActionType.RIGHT_CLICK,
                "move": ActionType.MOVE,
            }
            obs = LiveObservation(
                screen_summary=f"MCP {ctype} {args.get('label', '')}",
                suggested_action=act_map.get(ctype, ActionType.CLICK),
                candidate_element_ids=[int(el_id)] if el_id else [],
                target_description=str(args.get("label", "")),
                x_norm=int(args["x_norm"]) if args.get("x_norm") is not None else None,
                y_norm=int(args["y_norm"]) if args.get("y_norm") is not None else None,
                confidence=0.92,
            )
        elif name == "desktop_type":
            el_id = args.get("element_id")
            obs = LiveObservation(
                screen_summary="MCP type",
                suggested_action=ActionType.TYPE,
                candidate_element_ids=[int(el_id)] if el_id else [],
                target_description=str(args.get("label", "")),
                text_to_type=str(args.get("text", "")),
                clear_first=bool(args.get("clear_first", False)),
                press_enter=bool(args.get("press_enter", False)),
                confidence=0.92,
            )
        elif name == "desktop_hotkey":
            keys = [str(k) for k in (args.get("keys") or [])]
            obs = LiveObservation(
                screen_summary=f"MCP hotkey {'+'.join(keys)}",
                suggested_action=ActionType.HOTKEY,
                hotkey=keys,
                target_description="+".join(keys),
                confidence=0.92,
            )
        else:
            return {"status": "ERROR", "message": f"Unknown tool: {name}"}, None

        dec = self.decisions.decide("MCP tool call", snap, obs, [])
        if dec.safety_tier == SafetyTier.BLOCK:
            return {"status": "BLOCKED", "message": dec.reason}, None
        if dec.safety_tier == SafetyTier.CONFIRM:
            return {
                "status": "NEEDS_PHYSICAL_CONFIRMATION",
                "message": f"Blocked unattended MCP sensitive action: {dec.reason}",
            }, None
        if dec.action == ActionType.WAIT:
            return {"status": "NOT_FOUND_SKIPPED", "message": dec.reason}, None

        ok, msg = self.bridge.execute(dec, snap)
        st = "BLOCKED_SAFETY" if "BLOCKED_SAFETY" in msg else ("EXECUTED" if ok else "ERROR")
        return {"status": st, "message": msg, "visual_diff": self._visual_diff_after(prev_img) if ok else ""}, None

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC 2.0 messages from stdin and write responses to stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_jsonrpc(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
