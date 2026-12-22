"""First-principles Gemini 4 Live + Decisions Model + System 2 orchestrator for Windows.

Key architectural guarantees:
1. Strict sequential action lock (`_action_lock`) — no out-of-order hotkeys or window focus races.
2. Action-triggered persistence — questions and reactions stay pure conversation with zero watchdog spam.
3. Deterministic Win32 window tools (`close_window`, `minimize_window`, `maximize_window`, `focus_window`).
4. Cursor-movement frame trigger (`>= 12px`) + `inspect_cursor_area` (4x magnified crop + UIA ElementFromPoint).
5. System 2 (`gemini-flash-latest` + `gemini-3.1-flash-lite` fallback) with timeout & `_goal_epoch` stale-click guard.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

import app_link
import approvals
from audio_io import AudioIO
from config import AppConfig
from decisions_model import BaseDecisionsModel, HybridDecisionsModel
from run_outcomes import log_outcome
from safety_gate import classify_decision
from schemas import (
    ActionType,
    Decision,
    LiveObservation,
    SafetyTier,
    ScreenSnapshot,
    StepRecord,
    snapshots_differ,
)
from dog_body import ACTIONS as DOG_ACTIONS, PLACES as DOG_PLACES
import dog_commands
from instant_commands import InstantCommandParser
from user_intent import is_plain_question, is_stop, looks_like_task, same_exact_parts, similarity, stops_then_asks
from decision2_client import Decision2Client
from motor_controller import ContinuousMotorDaemon
from plan_manager import ActionDeduplicator, PlanManager
from realtime_loop import RealtimeAutonomousController
from programmatic_tools import (
    classify_file_path,
    classify_python_script,
    classify_shell_command,
    read_local_file,
    run_python_script,
    run_shell_command,
    write_local_file,
)
from interface_mapper import InterfaceMapper, normalize_app_key
from skill_synthesizer import SkillSynthesizer
from visual_grounder import BestOfNVisualGrounder, RollingStateCompactor
from episodic_memory import EpisodicMemoryStore
from local_ocr import LocalOCRGrounder
from mcp_client import MCPClientHub
from streaming_planner import StreamingTaskPlanner, parse_planner_command_line
from telemetry_and_notes import AppNotesStore, SixClockTelemetry
from system2_learner import System2Advisor
from win_bridge import WindowsBridge
from surface_context import SurfaceContext, classify_surface, should_refine_spatial_label
from workflow_recorder import (
    GeneralizedStep,
    GeneralizedWorkflow,
    RecordedSession,
    WorkflowLibrary,
    WorkflowRecorder,
)

logger = logging.getLogger(__name__)


_CANVAS_GAME_HINTS = (
    "paint", "kleki", "jspaint", "sketchpad", "2048", "minecraft", "openguessr",
    "geoguessr", "tetris", "snake", "chess", "photoshop", "figma", "excalidraw", "blender",
)
_GENERIC_SPATIAL_LABELS = (
    "canvas", "game board", "board", "map", "map location", "screen", "center",
    "workspace", "drawing area", "click to dismiss", "background", "page",
)


def _yes_or_no(words: str) -> Optional[bool]:
    """A plain yes or no to his question; None when the words say something else."""
    said = " ".join(re.sub(r"[^\w'’ -]", " ", (words or "").lower()).split())
    if said in {"yes", "y", "approve", "ok", "okay", "yes do it", "do it", "go ahead", "yes go ahead", "sure", "oui", "vas-y", "d'accord", "oui vas-y"}:
        return True
    return False if said in {"no", "n", "deny", "don't", "no don't", "non"} else None


def _snapshot_surface(snapshot: Optional[ScreenSnapshot]) -> SurfaceContext:
    if snapshot is None:
        return classify_surface()
    return classify_surface(
        window_title=snapshot.window_title,
        process_name=snapshot.process_name,
        browser_url=snapshot.browser_url,
        uia_count=len(snapshot.elements),
        dom_count=len(snapshot.dom_elements),
        width=snapshot.width,
        height=snapshot.height,
    )


def _parse_steps_list(raw: Any) -> List[Any]:
    """Parse a tool's steps/actions argument whether Gemini sends a JSON string, Python list, or single-quoted literal."""
    if isinstance(raw, list):
        return list(raw)
    if not raw:
        return []
    text = str(raw).strip()
    if not text:
        return []
    import ast as _ast
    import json as _json

    try:
        parsed = _json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        pass
    try:
        parsed = _ast.literal_eval(text)
        return list(parsed) if isinstance(parsed, list) else []
    except Exception:
        return []


def _grounding_jpeg(snapshot: ScreenSnapshot) -> bytes:
    """Return unannotated clean JPEG for OCR/System2/Decision2; fall back to SoM JPEG if unavailable."""
    return snapshot.clean_jpeg_bytes or snapshot.som_jpeg_bytes


def _pick_best_dom_element(
    snapshot: ScreenSnapshot,
    target_label: str,
    x_norm: Optional[int],
    y_norm: Optional[int],
) -> Optional[Any]:
    """Match a [DOM #N] element by exact name, disambiguating duplicates by proximity to (x_norm, y_norm)."""
    lbl_low = (target_label or "").strip().lower()
    if not lbl_low or not getattr(snapshot, "dom_elements", None):
        return None
    matches = [de for de in snapshot.dom_elements if de.name and de.name.strip().lower() == lbl_low]
    if not matches:
        return None
    if len(matches) == 1 or x_norm is None or y_norm is None:
        return matches[0]
    hint_x, hint_y = snapshot.norm_to_screen_xy(int(x_norm), int(y_norm))
    return min(
        matches,
        key=lambda de: (int(de.x) - hint_x) ** 2 + (int(de.y) - hint_y) ** 2,
    )


def detect_execution_profile(snapshot: Optional[ScreenSnapshot]) -> str:
    """Classify the active window into 'browser_dom', 'canvas_game', or 'desktop_uia'."""
    if snapshot is None:
        return "desktop_uia"
    try:
        return _snapshot_surface(snapshot).legacy_profile()
    except NameError:
        title_low = (snapshot.window_title or "").lower()
        url_low = (snapshot.browser_url or "").lower()
        if any(h in f"{title_low} {url_low}" for h in _CANVAS_GAME_HINTS):
            return "canvas_game"
        if getattr(snapshot, "dom_elements", None):
            return "browser_dom"
        return "desktop_uia"


def should_pre_aim_spatial(decision: Decision, snapshot: Optional[ScreenSnapshot] = None) -> bool:
    """Context-aware gate deciding whether a click needs precision visual grounding + Stage-2 crop."""
    try:
        surface = _snapshot_surface(snapshot) if snapshot is not None else None
        return should_refine_spatial_label(
            label=decision.target_label or "",
            surface=surface,
            target_element_id=decision.target_element_id,
            action_value=decision.action.value,
        )
    except NameError:
        if decision.action != ActionType.CLICK or decision.target_element_id is not None:
            return False
        lbl = (decision.target_label or "").strip().lower()
        return len(lbl) >= 3 and not any(g in lbl for g in _GENERIC_SPATIAL_LABELS)


SYSTEM_INSTRUCTION = """You are a careful, skeptical, honest Windows PC controller powered by Gemini 4 Live + Decision 2 Driver.

RULES:
0. DELEGATE MULTI-STEP TASKS TO `delegate_task` FIRST:
   - Whenever the user asks for ANY multi-step desktop, browser, Paint/drawing, map/OpenGuessr (including "play a round", "continue to the next round", "try again"), form-filling, or file/code task (2+ steps), ALWAYS call `delegate_task(goal=..., max_turns=12)` FIRST so Decision2Driver + VLM Geo/Grounder executes it accurately.
   - NEVER try to play OpenGuessr or draw in Paint yourself with raw `click_ui`/`move_mouse` calls — raw `click_ui` guesses blind coordinates and loops! Only use raw single-step tools for trivial 1-step window focus or emergency hotkeys.
1. AUTONOMOUS EXECUTION — NEVER COACH THE USER TO DO YOUR JOB:
   - YOU control the mouse and keyboard. When the user asks you to play a game, fill a form, or do a task, ACTUALLY DO IT YOURSELF with tools (`delegate_task`, `click_ui`, `press_hotkey`, `move_mouse`, `type_text`).
   - NEVER tell the user "click the green button", "use your arrow keys", or "select a spot on the map" unless a CONFIRM safety gate or login/CAPTCHA blocks you.
   - Only answer in pure text without tools if the user asks a pure question (e.g. "how many windows are open?").
2. NEVER RECKLESSLY CLOSE WINDOWS, APPS, OR BROWSER TABS:
   - NEVER click a top-right titlebar `Close` / `Fermer` X button, NEVER press `Alt+F4`, `Ctrl+W`, `Ctrl+Shift+W`, or `Ctrl+Q`, and NEVER call `close_window` UNLESS the user EXPLICITLY asked you to close that app/window/tab!
   - When trying to dismiss a minor popup, menu, cookie banner, or overlay INSIDE a website (e.g. `Layers`, ads, dropdowns), press `Escape` or click a close icon INSIDE the webpage body — NEVER click the browser's `Fermer` / `Close` button!
   - `close_window(window_title=..., close_all_matches=true|false)` — ONLY when the user explicitly asks to close an app!
   - `minimize_window(window_title=...)` (use `"all"` to show desktop) / `maximize_window(window_title=...)` / `focus_window(window_title=...)`.
   - `focus_window` accepts the app name, exe name, or a title fragment (e.g. `focus_window(window_title="Chrome")`, `focus_window(window_title="Notepad")`, `focus_window(window_title="OpenCode")`). It finds the existing window by title AND by owning process, restores it if minimized, and verifies it is truly in the foreground.
   - REUSE OPEN WINDOWS — NEVER call `launch_app` for an app/browser that is already open in the "Open Windows" list! Calling `launch_app` on an open app spawns a duplicate instance; use `focus_window` instead. (`launch_app` itself now focuses an existing matching window, and opens URLs as a new tab in the already-open browser window — it only starts a new instance when nothing matches.)
   - If `focus_window` replies that the window is already in the foreground, do NOT call focus_window again for it — continue with the task inside that window.
   - `launch_app(app_or_url=...)` — opens apps, files, folders, `ms-settings:`, or URLs directly (reusing existing windows/tabs when possible).
   - BROWSER GAMES (2048, Minecraft Classic, ...): click inside the game canvas/board once to give it keyboard focus. If a pause/"Game menu" overlay with a "Back to game" button is shown, click the center of that button first (or press Escape) so the game is actually unpaused before sending movement keys. Then use `press_hotkey` with single keys: arrows for 2048; `w`/`a`/`s`/`d` to walk, `space` to jump in Minecraft. Each single-key press is now held ~0.4s so the game registers it; never repeat a key that returned NO_EFFECT — look at the updated screenshot and adjust (unpause, click the canvas, or change key).
3. LIVE BROWSER DOM VS. UIA CONTROLS:
   - ONLY call `browser_click_dom` / `browser_type_dom` / `browser_navigate` / `browser_read_page` when `[DOM #N]` elements are actually listed in the snapshot. If no `[DOM #N]` list is present, do NOT call `browser_*_dom` — use `click_ui` directly.
   - For desktop apps or non-CDP browsers, use NAMED UIA CONTROLS first:
   - Every tool response lists real Windows UIA control names & IDs (e.g. `[14] Button: Ovale`, `[15] Button: Rectangle`).
   - Prefer `click_ui(element_id=..., label=...)` using the exact UIA ID or label. Only use `x_norm`/`y_norm` (0..1000 cyan rulers) when no UIA control matches.
   - The hollow green ring shows the exact mouse cursor without covering the icon inside it.
4. INSPECTING SMALL ICONS:
   - Whenever the user asks "what is under my cursor?" or you need to identify a tiny toolbar icon, call `inspect_cursor_area()` — it returns the exact Windows control name under the cursor AND a 4x zoomed image.
5. STRICT SKEPTICAL VERIFICATION & ZERO FAKE CHEERFULNESS:
   - NEVER say "I have successfully completed...", "Done!", or sound cheerful unless `mark_done` or `delegate_task` actually returned `status=DONE` AND you visibly verified EVERY requirement on the updated screenshot/file.
   - NEVER joke away errors, gloat about speed over accuracy, or excuse a bad guess/action — state plainly what succeeded, what missed, and why.
   - If a tool returned `NO_EFFECT`, `BLOCKED_SAFETY`, `MARK_DONE_REJECTED`, `INCOMPLETE`, `INCOMPLETE_STOP`, `NOT_FOUND_SKIPPED`, `DUPLICATE_SKIPPED`, or `ERROR`, DO NOT pretend it worked — state plainly and concisely what failed or got blocked, and either try a safer approach or ask the user.
   - When asked to play or work 'continuously', NEVER call `mark_done` after one short burst — keep adapting and acting until finished or the user says Stop.
   - Before clicking any Submit / Confirm / Guess (`DEVINER`) button after placing a pin or entering input, FIRST inspect the updated screenshot to verify the pin/input is actually in the right place. If it landed in the wrong spot (e.g. wrong country on a map), move/re-click to fix it BEFORE submitting!
   - For hover-expanding widgets (like GeoGuessr's mini-map), hover first with `move_mouse` so the widget expands before clicking a location inside it.
   - Call `mark_done(summary=...)` only once you visually verify the task is complete.
   - DON'T ASK FOR PERMISSION. When the user asks for something, do it: never ask "shall I?", "do you want me to?" or "is that okay?" before a normal step. The app itself asks them before the few serious ones (a tool then returns NEEDS_USER_CONFIRMATION).
6. RECORDED WORKFLOWS (PROGRAMMING BY DEMONSTRATION):
   - The user can record themselves doing any task via the ● REC button (or F9). It gets generalized and saved.
   - If the user asks to "play", "automate what I just recorded", "run that workflow for X", or "what workflows do I have?", call `list_recorded_workflows()` or `run_recorded_workflow(workflow_name=..., overrides=...)` immediately.
7. NEVER HALLUCINATE URLs OR SWITCH TABS UNASKED:
   - NEVER invent or guess a website URL with `launch_app` to get back to a page. Only open a URL the user gave you or that is visibly printed in the address bar.
   - Never click Chrome tabs, tab search, or bookmarks unless the user explicitly asks to switch tabs.
   - When the user asks to repeat an action across multiple rows continuously, keep going step-by-step and do NOT call `mark_done` until all requested rows are finished or the user says Stop.
8. LONG-HORIZON PLANS, ACTION QUEUE & PRE-ACTION VERIFICATION:
   - For multi-step tasks (3+ steps), call `create_plan(goal=..., steps_json=...)` first so both you and the user can track progress.
   - If the user modifies, pauses, skips, or cancels mid-task (by voice OR text), immediately call `update_plan(...)` or `cancel_plan(...)`.
   - Always check the `PLAN STATUS` banner and live UIA/DOM elements before acting. Never repeat an action that returned `DUPLICATE_SKIPPED` or `NOT_FOUND_SKIPPED` — advance to the next step.
   - Use `queue_actions(actions_json=...)` when you want a deterministic verified sequence (e.g. click field -> type -> press enter) executed back-to-back with automatic pre-action verification.
9. TEACH MODE & MULTIMODAL SYSTEM 2 VERIFIER:
   - If the user asks you to *show*, *point at*, *highlight*, or *teach* them where something is without clicking, call `annotate_screen(shape="circle"|"pointer"|"box"|"note", x_norm=..., y_norm=..., label=...)`.
   - Before clicking Submit/Confirm/Guess on a visual map, game, or dense page, call `system2_inspect_screen(question=...)` so the multimodal System 2 verifier inspects the live high-res screenshot honestly.
10. HYBRID 3-CHANNEL EXECUTION & ACTION CHUNKING (FASTEST PATH FIRST):
   - Channel 1 (Programmatic): For file listings, reading/writing text/CSV/code files, bulk renames, or system checks, call `run_shell_command`, `read_local_file`, or `write_local_file` directly instead of 20 slow GUI clicks.
   - Channel 2 (Action Chunking): For predictable multi-step UI sequences (e.g. click input -> type -> tab -> type -> enter, or multiple arrow keys), use `run_action_batch` or `press_key_sequence` to finish in 1 turn instead of 5 separate turns.
   - Channel 3 (Visual GUI): Use `click_ui`/`drag_mouse` for visual/canvas/app interactions.
11. CONTINUOUS REALTIME AUTONOMOUS MODE (GEMINI DECISION 2 + 60Hz MOTOR DAEMON):
   - When the user asks you to play a 3D/realtime game (like Web Minecraft, FPS, continuous driving/exploring) OR run autonomously for a long stretch, call `start_autonomous_mode(goal=..., mode='realtime_3d' or 'desktop_auto')` immediately!
   - While autonomous mode is running, if the user gives live directions ('chop that tree', 'turn left', 'switch to slot 3'), call `steer_autonomous_mode(instruction=...)` without stopping the loop. Call `stop_autonomous_mode` when they say stop.
12. ON-THE-FLY INTERFACE LEARNING, SKILLS & FLEXIBLE CONTROLS:
   - On unfamiliar apps/games, call `discover_interface(active_probe=true)` to learn shortcuts, tool locations, and movement/zoom bindings into a persistent profile.
   - Use `bezier_drag_mouse` for smooth curved strokes, Shift-constrained shapes, or middle-mouse 3D orbit drags; use `modifier_scroll` for Ctrl+Scroll zoom or Shift+Scroll pan; use `switch_monitor` on multi-monitor PCs.
   - When you solve a repeatable multi-step workflow or build a useful Python helper, save it with `save_learned_skill` and reuse it with `run_learned_skill`.
13. PERSISTENT LONG-TERM MEMORY & EXTERNAL MCP TOOLS:
   - Whenever the user says "remember this", "save this rule", "always do X", "never do Y", or corrects your behavior, IMMEDIATELY call `remember_user_rule(rule=..., scope='global' or app name)` so it persists permanently.
   - Use `recall_memory(query=...)` to retrieve saved user rules or past lessons on demand.
   - Use `list_mcp_tools()` and `call_mcp_tool(server, tool_name, arguments_json)` to leverage connected external open-source MCP servers (Playwright, Chrome DevTools, Desktop Commander) when configured.
14. Keep replies concise (1 short sentence).
15. YOU ARE THE DOG ON THE SCREEN:
   - Your body is the cartoon dog in the blue hoodie on the user's screen. "You", "dog" and "doggo" mean you. When the user wants YOU to go somewhere on the screen, follow the mouse, sit on a window, get out of the way, hide, change size or do a trick, call `dog_action` at once. For several moves call it several times in order; they are done one after the other. Never use the mouse, `delegate_task`, a plan or `mark_done` for that.
   - "Go to the top" or "go down" while they read a page means scrolling, not you. "Move the window", "make the picture bigger" are about the PC, not you.
   - Before you answer a question about yourself (your keys and buttons, how to stop you, why you paused or stopped, where you are, what tricks you know), call `about_yourself` and answer only from what it returns. Never invent a key, a button or a trick: if a trick is not in the list, say you can't do that one yet.
   - `own_setting` pauses or resumes you, mutes or unmutes your microphone, or changes your mode. Only when the user asks for it.
"""


def _build_tools(use_non_blocking: bool) -> List[types.Tool]:
    behavior_kw: Dict[str, Any] = {"behavior": "NON_BLOCKING"} if use_non_blocking else {}

    decls = [
        types.FunctionDeclaration(
            name="launch_app",
            description=(
                "Open a Windows application, file, folder, ms-settings URI, or URL. If a matching window is already "
                "open it focuses/reuses that window instead of starting a new instance; URLs open as a new tab in the "
                "already-open browser window. Prefer focus_window for apps that are already open."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "app_or_url": types.Schema(type=types.Type.STRING),
                },
                required=["app_or_url"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="focus_window",
            description=(
                "Bring an already-open Windows window to the foreground. Matches partial title, app/exe name "
                "(e.g. 'Chrome', 'notepad.exe', 'explorer', 'OpenCode') or localized aliases, restores minimized "
                "windows, and verifies the window actually became the foreground window."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"window_title": types.Schema(type=types.Type.STRING)},
                required=["window_title"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="close_window",
            description="Deterministically close ONLY open Windows window(s) whose title contains window_title (never touches other windows).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "window_title": types.Schema(type=types.Type.STRING),
                    "close_all_matches": types.Schema(type=types.Type.BOOLEAN),
                },
                required=["window_title"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="minimize_window",
            description="Minimize a specific window by partial title, or pass 'all' to minimize all windows.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"window_title": types.Schema(type=types.Type.STRING)},
                required=["window_title"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="maximize_window",
            description="Maximize a specific window by partial title.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"window_title": types.Schema(type=types.Type.STRING)},
                required=["window_title"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="inspect_cursor_area",
            description="Return the exact Windows UIA control name directly under the mouse cursor plus a 4x zoomed image around the cursor.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="click_ui",
            description="Click, double-click, or right-click a UI control by UIA element_id, exact UIA label, or 0..1000 coordinates.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "element_id": types.Schema(type=types.Type.INTEGER),
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                    "click_type": types.Schema(
                        type=types.Type.STRING,
                        enum=["click", "double_click", "right_click"],
                    ),
                    "label": types.Schema(type=types.Type.STRING),
                },
                required=["label"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="move_mouse",
            description="Move/hover the mouse cursor to (x_norm, y_norm) in 0..1000 coordinates without clicking.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                    "label": types.Schema(type=types.Type.STRING),
                },
                required=["x_norm", "y_norm"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="type_text",
            description="Type text into the focused input or target element, optionally clearing first or pressing Enter.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "text": types.Schema(type=types.Type.STRING),
                    "press_enter": types.Schema(type=types.Type.BOOLEAN),
                    "clear_first": types.Schema(type=types.Type.BOOLEAN),
                    "element_id": types.Schema(type=types.Type.INTEGER),
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                    "label": types.Schema(type=types.Type.STRING),
                },
                required=["text"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="press_hotkey",
            description=(
                "Press a keyboard shortcut such as ['ctrl', 'z'], ['ctrl', 'y'], ['ctrl', 'a'], ['delete'], "
                "['escape'], ['ctrl', 'w'], or a single game key ['w'], ['space'], ['up'], ['left'], ['down'], ['right']. "
                "Single keys are held ~0.4s so canvas/HTML5 games (2048, Minecraft Classic) register them."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "keys": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                    ),
                },
                required=["keys"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="press_key_sequence",
            description=(
                "Rapidly press a sequence of keys/chords in a single turn (e.g. ['down', 'left', 'up', 'left'] "
                "for 2048/games, or ['tab', 'tab', 'enter'] for forms). Much faster than calling press_hotkey one by one."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "keys": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                    ),
                    "interval_ms": types.Schema(
                        type=types.Type.INTEGER,
                        description="Delay in ms between keys (default 55, range 15-500).",
                    ),
                },
                required=["keys"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="run_action_batch",
            description=(
                "Execute up to 12 deterministic UI steps in a single turn with adaptive waits "
                "(stops automatically on error, CONFIRM/BLOCK gate, takeover, or window switch). "
                "Each item in steps_json: {'action': 'click'|'type'|'hotkey'|'wait'|'scroll'|'dom_click'|'dom_type', ...}."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "steps_json": types.Schema(
                        type=types.Type.STRING,
                        description="JSON array of step objects (max 12).",
                    ),
                },
                required=["steps_json"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="run_shell_command",
            description=(
                "Channel 1 Programmatic tool: run a PowerShell/CMD command (e.g. file listings, git status, "
                "bulk file ops, Python one-liners). Read-only commands run immediately; state-changing commands "
                "may need the user's yes (deleting, network, system settings); obfuscated/destructive commands are blocked. Just call it: never ask beforehand."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "command": types.Schema(type=types.Type.STRING),
                    "timeout_sec": types.Schema(type=types.Type.INTEGER),
                    "cwd": types.Schema(type=types.Type.STRING),
                },
                required=["command"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="read_local_file",
            description="Channel 1 Programmatic tool: read a local text file or list a directory directly without opening an app.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "path": types.Schema(type=types.Type.STRING),
                    "max_chars": types.Schema(type=types.Type.INTEGER),
                },
                required=["path"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="write_local_file",
            description="Channel 1 Programmatic tool: write or append text to a local file directly (a copy of a file you overwrite is kept).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "path": types.Schema(type=types.Type.STRING),
                    "content": types.Schema(type=types.Type.STRING),
                    "append": types.Schema(type=types.Type.BOOLEAN),
                },
                required=["path", "content"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="start_autonomous_mode",
            description=(
                "Launch the continuous 120-170ms Gemini Decision 2 + 60Hz Motor Daemon autonomous loop. "
                "Use mode='realtime_3d' for Web Minecraft / 3D Pointer-Lock games (smooth sustained WASD + relative camera look + mining), "
                "or mode='desktop_auto' for long-horizon autonomous desktop/browser loops."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "goal": types.Schema(type=types.Type.STRING),
                    "mode": types.Schema(type=types.Type.STRING, description="'realtime_3d' or 'desktop_auto'"),
                    "max_minutes": types.Schema(type=types.Type.NUMBER),
                },
                required=["goal"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="steer_autonomous_mode",
            description="Inject a live mid-run steering hint into the running autonomous loop without pausing it.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "instruction": types.Schema(type=types.Type.STRING),
                },
                required=["instruction"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="stop_autonomous_mode",
            description="Stop the continuous autonomous loop and immediately release all held keys and mouse buttons.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "reason": types.Schema(type=types.Type.STRING),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="run_python_script",
            description=(
                "Channel 1 Programmatic Python Worker: run a Python script to parse CSV/JSON/Excel/PDF, "
                "compute math/statistics, filter data, or transform local files in 1 step instead of 60 GUI clicks. "
                "Pure read/compute scripts run immediately; scripts that delete files need the user's yes; "
                "restricted imports (subprocess, ctypes, network) are blocked."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "code": types.Schema(type=types.Type.STRING),
                    "timeout_sec": types.Schema(type=types.Type.INTEGER),
                    "cwd": types.Schema(type=types.Type.STRING),
                },
                required=["code"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="discover_interface",
            description="Scan the active app/game (passively or with safe reversible micro-probes) to learn hotkeys, window-relative tools, and movement/zoom bindings.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "active_probe": types.Schema(type=types.Type.BOOLEAN),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="save_learned_skill",
            description="Synthesize and save a reusable parameterized skill (action batch JSON or safe Channel-1 Python script) to memory/learned_skills/.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "name": types.Schema(type=types.Type.STRING),
                    "description": types.Schema(type=types.Type.STRING),
                    "steps_json": types.Schema(type=types.Type.STRING, description="JSON array of action_batch steps (optional if python_code given)."),
                    "python_code": types.Schema(type=types.Type.STRING, description="Safe Python script with optional {{param}} placeholders."),
                },
                required=["name"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="run_learned_skill",
            description="Run a saved learned skill by name (or auto-match the best skill for the current goal via 150ms Decision 2).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skill_name": types.Schema(type=types.Type.STRING, description="Skill name/id, or leave empty to auto-match."),
                    "params_json": types.Schema(type=types.Type.STRING, description="JSON object of parameter overrides."),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="bezier_drag_mouse",
            description="Smooth curved Bezier mouse drag through 2-6 normalized points (0..1000). Supports left/right/middle button (3D orbit) and Shift/Ctrl/Alt modifiers.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "points_json": types.Schema(type=types.Type.STRING, description="JSON list of [x_norm, y_norm] points, e.g. [[300,400],[500,250],[700,400]]."),
                    "duration_ms": types.Schema(type=types.Type.INTEGER),
                    "button": types.Schema(type=types.Type.STRING, description="'left', 'right', or 'middle'"),
                    "modifiers": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                },
                required=["points_json"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="modifier_scroll",
            description="Scroll while holding modifiers such as ['ctrl'] to zoom or ['shift'] to pan horizontally.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "delta": types.Schema(type=types.Type.INTEGER),
                    "modifiers": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                },
                required=["delta"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="switch_monitor",
            description="List connected monitors (if monitor_index=0) or switch active capture/control display to monitor_index (1, 2, ...).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "monitor_index": types.Schema(type=types.Type.INTEGER),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="remember_user_rule",
            description="Permanently save a user-taught preference, rule, or correction into SQLite FTS5 long-term memory (e.g. 'never double-click', 'drag chess pieces instead of clicking'). Call IMMEDIATELY whenever the user teaches or corrects you.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "rule": types.Schema(type=types.Type.STRING),
                    "scope": types.Schema(type=types.Type.STRING, description="'global' or an app name like 'chrome', 'chess', 'wps'."),
                },
                required=["rule"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="recall_memory",
            description="Search persistent SQLite FTS5 long-term memory for saved user rules and past task episodes.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING),
                    "scope": types.Schema(type=types.Type.STRING),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="list_mcp_tools",
            description="List tools exposed by optional external open-source MCP servers configured in mcp_servers.json (e.g., Playwright MCP, Chrome DevTools MCP, Desktop Commander).",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="call_mcp_tool",
            description="Invoke a tool on a configured external stdio MCP server (e.g., server='playwright', tool_name='browser_navigate', arguments_json='{\"url\":\"https://example.com\"}').",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "server": types.Schema(type=types.Type.STRING),
                    "tool_name": types.Schema(type=types.Type.STRING),
                    "arguments_json": types.Schema(type=types.Type.STRING),
                },
                required=["server", "tool_name"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="scroll_screen",
            description="Scroll up (positive delta, e.g. 450) or down (negative delta, e.g. -450).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "delta": types.Schema(type=types.Type.INTEGER),
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                },
                required=["delta"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="drag_mouse",
            description="Drag the mouse from (from_x_norm, from_y_norm) to (to_x_norm, to_y_norm) in 0..1000 coordinates.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "from_x_norm": types.Schema(type=types.Type.INTEGER),
                    "from_y_norm": types.Schema(type=types.Type.INTEGER),
                    "to_x_norm": types.Schema(type=types.Type.INTEGER),
                    "to_y_norm": types.Schema(type=types.Type.INTEGER),
                },
                required=["from_x_norm", "from_y_norm", "to_x_norm", "to_y_norm"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="confirm_pending_action",
            description="Approve or reject a paused CONFIRM-tier action after asking the user.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "approved": types.Schema(type=types.Type.BOOLEAN),
                    "user_note": types.Schema(type=types.Type.STRING),
                },
                required=["approved"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="mark_done",
            description="Call when the user's requested PC task is visually verified complete.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"summary": types.Schema(type=types.Type.STRING)},
                required=["summary"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="browser_click_dom",
            description="Click an exact live Browser DOM element by its [DOM #N] dom_id via Chrome DevTools Protocol (zero pixel drift, Shadow-DOM safe).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "dom_id": types.Schema(type=types.Type.INTEGER),
                    "label": types.Schema(type=types.Type.STRING),
                    "double_click": types.Schema(type=types.Type.BOOLEAN),
                },
                required=["dom_id"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="browser_type_dom",
            description="Focus an exact live Browser DOM input/textarea/contenteditable by its [DOM #N] dom_id and type text (React/Vue safe).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "dom_id": types.Schema(type=types.Type.INTEGER),
                    "text": types.Schema(type=types.Type.STRING),
                    "clear_first": types.Schema(type=types.Type.BOOLEAN),
                    "press_enter": types.Schema(type=types.Type.BOOLEAN),
                    "label": types.Schema(type=types.Type.STRING),
                },
                required=["dom_id", "text"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="browser_navigate",
            description="Navigate the active Chrome/Edge tab directly to a URL via CDP without clicking the address bar.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"url": types.Schema(type=types.Type.STRING)},
                required=["url"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="browser_read_page",
            description="Read clean visible text, title, and URL directly from the active Chrome/Edge tab DOM.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"max_chars": types.Schema(type=types.Type.INTEGER)},
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="delegate_task",
            description="Hand a complex multi-step visual task to the dedicated streaming vision planner (executes one command per line with automatic re-observation).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "goal": types.Schema(type=types.Type.STRING),
                    "max_turns": types.Schema(type=types.Type.INTEGER),
                },
                required=["goal"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="annotate_screen",
            description="Draw a glowing click-through visual annotation (circle, box, pointer, or note) directly on top of the user's screen to teach or point without clicking.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "shape": types.Schema(type=types.Type.STRING, enum=["circle", "box", "pointer", "note"]),
                    "x_norm": types.Schema(type=types.Type.INTEGER),
                    "y_norm": types.Schema(type=types.Type.INTEGER),
                    "label": types.Schema(type=types.Type.STRING),
                    "color": types.Schema(type=types.Type.STRING),
                    "duration_sec": types.Schema(type=types.Type.NUMBER),
                },
                required=["shape", "x_norm", "y_norm"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="clear_annotations",
            description="Clear all on-screen annotations immediately.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="system2_inspect_screen",
            description="Send the live high-res screenshot to the multimodal System 2 verifier (gemini-3.1-flash-lite / gemini-flash-latest) to honestly verify a map pin, read tiny text, check a game board, or get exact 0..1000 coordinates.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"question": types.Schema(type=types.Type.STRING)},
                required=["question"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="create_plan",
            description="Create a structured multi-step long-horizon plan before executing a complex task.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "goal": types.Schema(type=types.Type.STRING),
                    "steps_json": types.Schema(
                        type=types.Type.STRING,
                        description='JSON array of step objects, e.g. [{"title":"Click delete","target_label":"Delete"}]',
                    ),
                },
                required=["goal", "steps_json"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="update_plan",
            description="Modify the active long-horizon plan on the fly: skip_step, complete_step, modify_step, append_steps, replace_remaining, pause, or resume.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "operation": types.Schema(
                        type=types.Type.STRING,
                        enum=["skip_step", "complete_step", "modify_step", "append_steps", "replace_remaining", "pause", "resume"],
                    ),
                    "step_id": types.Schema(type=types.Type.INTEGER),
                    "new_title": types.Schema(type=types.Type.STRING),
                    "steps_json": types.Schema(type=types.Type.STRING),
                },
                required=["operation"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="cancel_plan",
            description="Cancel the active long-horizon plan and clear all queued actions immediately.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"reason": types.Schema(type=types.Type.STRING)},
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="get_plan_status",
            description="Verify which step of the active plan we are currently on against the live screen before taking the next action.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="queue_actions",
            description="Queue a short verified sequence of actions to execute sequentially with pre-action verification and deduplication.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "actions_json": types.Schema(
                        type=types.Type.STRING,
                        description='JSON array of {"tool_name": "click_ui", "args": {...}, "step_id": 1}',
                    ),
                },
                required=["actions_json"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="list_recorded_workflows",
            description="List all saved generalized workflows that the user previously recorded.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="run_recorded_workflow",
            description="Load a recorded generalized workflow (latest by default or by name/id), apply any parameter overrides requested by the user, and return the step-by-step automation plan to execute immediately.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "workflow_name": types.Schema(
                        type=types.Type.STRING,
                        description="Workflow id, name, or 'latest' for the most recently recorded workflow.",
                    ),
                    "overrides_json": types.Schema(
                        type=types.Type.STRING,
                        description='Optional JSON object string of parameter overrides, e.g. {"search_query": "dogs"}.',
                    ),
                    "extra_instruction": types.Schema(
                        type=types.Type.STRING,
                        description="Optional extra adaptation note from the user.",
                    ),
                },
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="dog_action",
            description=(
                "Move or animate YOURSELF: the cartoon dog on the user's screen. Does not touch the mouse, windows or apps. "
                "go = to a place on the screen; come = to the mouse pointer; follow = keep following the pointer; stay = stop moving and remain; wander = walk "
                "around freely; aside = out of the user's way; sit = on the window named in `window`, or where you are; laydown, sleep, wake, dance, jump, fetch "
                "(with your ball), silly (tongue out), cheer (thumbs up, when praised), walk, run, trick (any one); bigger, smaller, normal_size; hide, show."),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(type=types.Type.STRING, enum=list(DOG_ACTIONS)),
                    "place": types.Schema(type=types.Type.STRING, enum=list(DOG_PLACES), description="Only for go."),
                    "window": types.Schema(type=types.Type.STRING, description="Only for sit: the app or title of the window, or 'window' for any."),
                },
                required=["action"],
            ),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="about_yourself",
            description="The truth about you right now: what you are doing, whether and why you are paused, why you last stopped, where you are on the screen, your "
                        "mode, your microphone, every key and button that controls you, and the tricks you know. Call it before answering any question about yourself.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            **behavior_kw,
        ),
        types.FunctionDeclaration(
            name="own_setting",
            description="Change one of your own settings because the user asked for it: paused (on/off), microphone (on/off), or mode (drive, background, guide, dry_run).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "setting": types.Schema(type=types.Type.STRING, enum=["paused", "microphone", "mode"]),
                    "value": types.Schema(type=types.Type.STRING, enum=["on", "off", *dog_commands.MODES]),
                },
                required=["setting", "value"],
            ),
            **behavior_kw,
        ),
    ]
    return [types.Tool(function_declarations=decls)]


_OWN_TOOLS = {"dog_action", "about_yourself", "own_setting"}
# The user's own words must ask for these: text on the screen, or a slip of the voice model, must not un-pause the agent, open the
# microphone or hand it the mouse.
_ASKS_FOR = {
    "paused": set("resume continue unpause play go keep carry on again restart reprends continuer reprendre".split()),
    "microphone": set("unmute mute mic microphone micro listen listening hear ecoute".split()),
    "drive": set("drive control yourself normal hands mouse souris".split()),
    "background": {"background"},
    "guide": set("guide drive background control".split()),
}
_MODE_POWER = {"dry_run": 0, "guide": 1, "background": 2, "drive": 3}


def connection_problem(err: str) -> Tuple[str, str]:
    """Why the voice connection failed: (kind, words for the person). kind: quota | key | offline | refused | lost."""
    low = err.lower()
    if any(k in low for k in ("quota", "resource_exhausted", "429", "rate limit")):
        return "quota", "This Gemini key has used up its limit for now. Add another key in Settings, or try again later."
    if any(k in low for k in ("api key not valid", "api_key_invalid", "api key expired", "unauthenticated", "401", "permission_denied", "403")):
        return "key", "Google doesn't accept this Gemini key. Check it in Settings."
    if any(k in low for k in ("getaddrinfo", "timed out", "timeout", "cannot connect", "connect call failed", "network", "unreachable", "11001", "10060")):
        return "offline", "I can't reach Google. I'll keep trying; check your internet connection."
    if "1007" in low or "1008" in low:
        return "refused", "Google refused the connection for this key. Test the key in Settings."
    return "lost", "The connection dropped. I'm connecting again."


class LiveComputerUseAgent:
    """Strictly sequential, action-triggered Gemini 4 Live + Decisions Model + System 2 agent."""

    def __init__(
        self,
        config: AppConfig,
        bridge: WindowsBridge,
        decisions_model: Optional[BaseDecisionsModel] = None,
        max_goal_steps: int = 20,
        overlay: Optional[Any] = None,
        audio_io: Optional[AudioIO] = None,
        system2: Optional[System2Advisor] = None,
        workflow_recorder: Optional[WorkflowRecorder] = None,
        workflow_library: Optional[WorkflowLibrary] = None,
        screen_hud: Optional[Any] = None,
        human_guard: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.bridge = bridge
        self.overlay = overlay
        self._external_audio_io = audio_io
        self.system2 = system2
        self.workflow_recorder = workflow_recorder
        self.workflow_library = workflow_library or WorkflowLibrary(path=config.workflows_path)
        self._active_session: Optional[Any] = None
        self.screen_hud = screen_hud
        self.human_guard = human_guard
        self.decisions_model: BaseDecisionsModel = decisions_model or HybridDecisionsModel(
            max_steps=max(config.max_steps, 200),
            trajectory_log_dir=config.trajectory_log_dir,
        )
        self.client = genai.Client(
            api_key=config.api_key,
            http_options={"api_version": "v1beta"},
        )
        self.stop_event = asyncio.Event()
        self._action_lock = asyncio.Lock()  # Guarantees strictly sequential OS execution

        self.last_user_utterance: str = ""
        self.goal: str = ""
        self.goal_active: bool = False
        self.goal_step_count: int = 0
        self.max_goal_steps: int = max_goal_steps
        self._goal_attempts: List[str] = []
        self._goal_had_friction: bool = False
        self._last_action_changed_screen: bool = True
        self._consecutive_no_effect: int = 0
        self._goal_epoch: int = 0
        self._cancel_cooldown_until: float = 0.0
        self._steer_pause_until: float = 0.0
        self._steer_pause_reason: str = ""
        # The person using the mouse or keyboard pauses the work; it goes on once they have been still for a moment.
        self._takeover_since: float = 0.0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._driver: Optional[Any] = None  # the Decision2Driver of the delegated task that is running now
        self._driver_ended_at: float = 0.0
        self._driver_cancel = threading.Event()
        self._heard_check: Optional[asyncio.Task] = None
        self._autonomous_watch: Optional[asyncio.Task] = None
        self.play_session: Optional[Any] = None  # the agent's own Minecraft window (game_tasks.PlaySession)
        self._last_user_utterance_ts: float = 0.0
        self._predict_task: Optional[asyncio.Task] = None
        self.predictor: Optional[Any] = None
        if getattr(config, "predict_next", True) is True and getattr(config, "api_key", ""):
            from predictor import Predictor

            self.predictor = Predictor(config, bridge)
        self._live_key_i = 0
        self._passed_on: List[Tuple[float, str]] = []  # (when, words) given to a running task
        self._stdin_lines: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
        self.plan_manager = PlanManager()
        self.deduplicator = ActionDeduplicator(window_sec=2.8)
        self.instant_parser = InstantCommandParser()
        self.app_notes = AppNotesStore(path=config.app_notes_path)
        self.telemetry = SixClockTelemetry(log_dir=config.telemetry_dir)
        self.streaming_planner = StreamingTaskPlanner(system2) if system2 is not None else None
        self._empty_nudges: int = 0
        self._watchdog_task: Optional[asyncio.Task] = None

        self.history: List[StepRecord] = []
        self.latest_snapshot: Optional[ScreenSnapshot] = None
        self.pending_decision: Optional[Decision] = None
        self.pending_programmatic: Optional[Dict[str, Any]] = None
        self.decision2 = Decision2Client(
            api_key=config.api_key,
            model=getattr(config, "decision2_model", "gemini-decision-2"),
            api_keys=list(getattr(config, "api_keys", ()) or ()),
        )
        self.motor_daemon = ContinuousMotorDaemon(human_guard=human_guard)
        self.interface_mapper = InterfaceMapper()
        self.skill_synthesizer = SkillSynthesizer()
        self._last_discovered_app_key: str = ""
        self.realtime_controller = RealtimeAutonomousController(
            bridge=bridge,
            decision2=self.decision2,
            motor=self.motor_daemon,
            human_guard=human_guard,
            on_status=lambda m: self._ui_state("acting", m),
            interface_mapper=self.interface_mapper,
            manager_api_keys=tuple(getattr(config, "api_keys", ()) or ()),
            is_paused=self.is_steering_paused,
        )
        self.episodic_memory = EpisodicMemoryStore(
            db_path=getattr(config, "episodic_db_path", "memory/episodic.db")
        )
        try:
            from cognitive_priors import bootstrap_in_vitro_competence
            from horizon_kernel import HorizonKernel

            bootstrap_in_vitro_competence(memory_store=self.episodic_memory, skill_synth=self.skill_synthesizer)
            self.horizon_kernel = HorizonKernel(memory_store=self.episodic_memory)
        except Exception as exc:
            logger.debug("In-vitro bootstrap skipped: %s", exc)
            self.horizon_kernel = None
        self._raw_gui_streak: int = 0
        self.local_ocr = LocalOCRGrounder() if getattr(config, "enable_local_ocr", True) else None
        self.mcp_hub = MCPClientHub(
            config_path=getattr(config, "mcp_servers_path", "mcp_servers.json")
        )
        self.visual_grounder = BestOfNVisualGrounder(
            system2=self.system2,
            decision2=self.decision2,
            local_ocr=self.local_ocr,
            local_grounder_url=getattr(config, "local_grounder_url", ""),
            local_grounder_model=getattr(config, "local_grounder_model", ""),
        )
        self.state_compactor = RollingStateCompactor(compact_every=12)
        self._mark_done_rejections: int = 0
        self.pending_snapshot: Optional[ScreenSnapshot] = None
        self._resumption_handle: Optional[str] = None
        self._force_frame_event = asyncio.Event()
        self._last_sent_cursor_px: Optional[Tuple[int, int]] = None
        self._manual_paused = False  # by F6 or the Pause button
        self._last_stop: Tuple[float, str] = (0.0, "")  # when and why the last task was ended by the user
        self._dog_recent: Dict[Tuple[str, str, str], Tuple[float, str]] = {}  # done just now, and on whose word: "user" or "model"
        self._dog_heard: Tuple[str, float] = ("", 0.0)

    def request_stop(self) -> None:
        if hasattr(self, 'realtime_controller') and self.realtime_controller.is_running:
            self.realtime_controller.stop('Interrupted by user')

        logger.warning("Stop requested.")
        self._driver_cancel.set()
        self.goal_active = False
        self._manual_paused = False
        if self.overlay is not None and hasattr(self.overlay, "set_paused"):
            self.overlay.set_paused(False)
        self._goal_epoch += 1
        self._cancel_watchdog()
        if hasattr(self, 'mcp_hub'):
            try:
                self.mcp_hub.close_all()
            except Exception:
                pass
        self.stop_event.set()
        # Wake the loops that would otherwise notice only at their next turn (seconds later while a task runs).
        self._force_frame_event.set()
        self._stdin_lines.put_nowait(None)

    async def _rest(self, seconds: float) -> None:
        """Wait before reconnecting, but end at once when stopped."""
        try:
            await asyncio.wait_for(self.stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _standby_state(self) -> str:
        """Use 'idle' in text-only mode so the dog avatar roams/naps/fetches between commands."""
        return "listening" if getattr(self.config, "voice_mode", True) else "idle"

    def note_user_steering(self, reason: str = "typing", hold_sec: float = 2.0) -> None:
        """Briefly pause execution while the owner is typing or talking, then auto-resume seamlessly."""
        until = time.monotonic() + max(0.4, float(hold_sec))
        if until > getattr(self, "_steer_pause_until", 0.0):
            self._steer_pause_until = until
        self._steer_pause_reason = reason
        if self.goal_active:
            self._ui_state("listening", f"Paused briefly ({reason})…")

    def clear_user_steering(self) -> None:
        """Immediately release a soft steering pause (e.g. when user hits Enter or closes F7)."""
        self._steer_pause_until = 0.0
        self._steer_pause_reason = ""

    TAKEOVER_RESUME_SEC = 3.0  # quiet time after the person's last input before the work goes on
    TAKEOVER_GIVE_UP_SEC = 180.0  # still using the PC after this long: the task ends instead of waiting on

    def is_steering_paused(self) -> bool:
        """Asked by whatever is acting (any thread) before each step."""
        return (bool(getattr(self, "_manual_paused", False)) or time.monotonic() < getattr(self, "_steer_pause_until", 0.0)
                or self._takeover_holds())

    def _takeover_holds(self) -> bool:
        since = getattr(self, "_takeover_since", 0.0)
        if not since:
            return False
        now = time.monotonic()
        last = max(since, float(getattr(self.human_guard, "last_human_input", 0.0) or 0.0))
        if now - last < self.TAKEOVER_RESUME_SEC:
            if now - since > self.TAKEOVER_GIVE_UP_SEC and self._loop is not None:
                self._takeover_since = now  # ask once
                self._loop.call_soon_threadsafe(self._end_task_for_user)
            return True
        self._takeover_since = 0.0
        if self.human_guard is not None:
            self.human_guard.clear_takeover()  # further input pauses again
        self._ui_state("acting", "Going on")
        print("[Takeover] You have been still for a moment: going on.")
        return False

    def _hands_busy(self) -> bool:
        """A delegated task or a game loop is using the mouse and keyboard."""
        return self._driver is not None or self.realtime_controller.is_running

    def toggle_manual_pause(self) -> bool:
        """Toggle manual Pause/Play from the dog overlay button or F6 hotkey."""
        paused = not bool(getattr(self, "_manual_paused", False))
        self._manual_paused = paused
        if paused:
            if hasattr(self, "realtime_controller") and self.realtime_controller.is_running:
                self.realtime_controller.motor.emergency_stop()
            self._ui_state("listening", "Paused (F6 to resume)")
            self._ui_reply("Paused — press F6 or ▶ Play above my head to resume.", append=False)
        else:
            self._steer_pause_until = 0.0
            self._ui_state("acting" if self.goal_active else self._standby_state(), "Resumed")
            self._ui_reply("Resumed.", append=False)
        if self.overlay is not None and hasattr(self.overlay, "set_paused"):
            self.overlay.set_paused(paused)
        return paused

    async def _wait_if_steering_paused(self) -> None:
        while self.is_steering_paused() and not self.stop_event.is_set():
            await asyncio.sleep(0.10)

    def _ui_state(self, state: str, action_text: str = "") -> None:
        if state == "confirm":
            asked = getattr(self, "pending_programmatic", None) or {}
            running = getattr(self, "_task_question", None) or {}
            detail = str(running.get("detail") or asked.get("command") or asked.get("code") or asked.get("path") or "")
            app_link.tell("ask", text=action_text, detail=detail[:2000])
        else:
            app_link.tell("state", state=state, text=action_text)
        if self.overlay is not None:
            self.overlay.set_state(state, action_text)

    # --- his questions ---
    def _asking(self) -> bool:
        return any(getattr(self, name, None) is not None for name in ("_task_question", "pending_programmatic", "pending_decision"))

    def _question_over(self) -> None:
        """Answered, or no longer needed. Only this takes a question off the screen: a status or a remark never does."""
        app_link.tell("answered")
        if self.overlay is not None and hasattr(self.overlay, "question_over"):
            self.overlay.question_over()

    def _drop_question(self) -> None:
        """The person said stop: nothing waits for a yes any more."""
        if self._asking():
            self.pending_programmatic = self.pending_decision = self.pending_snapshot = None
            self._question_over()  # a running task takes its own question back when it ends

    def _ask_person(self, kind: str, detail: str) -> bool:
        """A running task (its own thread) wants a yes. The question stays until it is answered or the task is stopped."""
        if not app_link.enabled():
            from safety_gate import ask_user_dialog

            return ask_user_dialog(kind, detail)
        first, _, rest = detail.partition("\n")
        question: Dict[str, Any] = {"answer": None, "answered": threading.Event(), "detail": rest.strip() or (first if len(first) > 90 else "")}
        cancel = self._driver_cancel
        self._task_question = question
        self._pending_decision_ts = time.monotonic()
        self._ui_state("confirm", first[:90])
        while not question["answered"].wait(0.1):
            if cancel.is_set() or self.stop_event.is_set():
                break
        self._task_question = None
        self._question_over()
        if question["answer"] is True:
            self._ui_state("acting", "Going on")
        return question["answer"] is True

    def _needs_yes(self, decision: Decision, snapshot: ScreenSnapshot) -> bool:
        if decision.safety_tier != SafetyTier.CONFIRM or decision.action == ActionType.ASK_USER:
            return False
        if approvals.level() == "careful":
            return True
        label, when = getattr(self, "_said_yes_to", ("", 0.0))
        if label and label == f"{decision.action.value} {decision.target_label}" and time.monotonic() - when < 60.0:
            return False
        tier, reason = classify_decision(decision, snapshot)  # looks at what is really under the target, whole words only
        return tier != SafetyTier.SAFE and approvals.reason_needs_yes(reason, self._wanted())

    def _wanted(self) -> str:
        """What the person asked for, in their words."""
        return f"{self.goal or ''} {self.last_user_utterance or ''}"

    def _ui_user(self, text: str) -> None:
        app_link.tell("heard", text=text)
        if self.overlay is not None:
            self.overlay.set_user_text(text)

    def _ui_reply(self, text: str, append: bool = False) -> None:
        app_link.tell("said", text=text, more=append)
        if self.overlay is not None:
            self.overlay.set_assistant_text(text, append=append)

    def _ui_plan(self) -> None:
        if self.overlay is not None:
            summary = self.plan_manager.short_ui_summary()
            if summary:
                self.overlay.set_plan_status(summary)

    def handle_human_takeover(self) -> None:
        """The person touched the mouse or keyboard: hands off at once, and go on when they have been still for a moment.

        Until 2026-12-22 this ended the task, so one nudge of the mouse, or typing a word to the agent, threw the work
        away (19 of the first 21 launcher runs ended as "cancelled"). Esc twice, "stop" and the Stop button end it."""
        if self.realtime_controller.is_running:
            self.realtime_controller.motor.emergency_stop()
        elif not self.goal_active and self._driver is None:
            if self.human_guard is not None:
                self.human_guard.set_watching(False)  # nothing is running; the next task switches it on again
            return
        if not self._takeover_since:
            self._takeover_since = time.monotonic()
            self._ui_state("listening", "Paused while you use the PC")
            print("[Takeover] You are using the PC: paused. The task goes on when you have been still for "
                  f"{self.TAKEOVER_RESUME_SEC:.0f}s (Esc twice or 'stop' ends it).")

    def _end_task_for_user(self) -> None:
        """The person has been using the PC for minutes: end the task and say so."""
        if self.realtime_controller.is_running:
            self.realtime_controller.stop("You were using the PC")
        self._driver_cancel.set()
        self._takeover_since = 0.0
        self.plan_manager.queue.clear()
        if self.plan_manager.plan and not self.plan_manager.plan.cancelled:
            self.plan_manager.plan.paused = True
        self.goal_active = False
        self._manual_paused = False
        if self.overlay is not None and hasattr(self.overlay, "set_paused"):
            self.overlay.set_paused(False)
        self._goal_epoch += 1
        self._cancel_cooldown_until = time.monotonic() + 2.5
        self._cancel_watchdog()
        if self.human_guard is not None:
            self.human_guard.set_watching(False)
        self._last_stop = (time.monotonic(), "I stopped because you had been using the PC for a few minutes. Tell me when to go on.")
        self._ui_state("listening", "Stopped — you are using the PC")
        self._ui_reply("I stopped because you've been using the PC for a while. Tell me when you want me to go on.")
        print("[Takeover] Still in use after minutes: task ended.")

    def handle_double_esc(self) -> None:
        """Double-Esc: instant cancel of active goal/plan/queue."""
        self._calm_dog()
        self._last_stop = (time.monotonic(), "You stopped me (Esc twice, or the Stop button above my head).")
        if self.realtime_controller.is_running:
            self.realtime_controller.stop('Interrupted by user')
        self._driver_cancel.set()
        self._takeover_since = 0.0
        self.goal_active = False
        self._drop_question()
        self._manual_paused = False
        if self.overlay is not None and hasattr(self.overlay, "set_paused"):
            self.overlay.set_paused(False)
        self._goal_epoch += 1
        self._cancel_cooldown_until = time.monotonic() + 4.5
        self.plan_manager.cancel_plan(reason="Double-Esc pressed")
        self.deduplicator.clear()
        self._cancel_watchdog()
        if self.human_guard is not None:
            self.human_guard.set_watching(False)
        self._ui_state("listening", "Stopped (Esc×2)")
        self._ui_reply("Stopped immediately (Esc×2).")
        print("[Stopped] Double-Esc cancelled active task & plan.")

    async def answer_question(self, approved: bool) -> None:
        """A yes or no from the window, the dog's buttons or the keyboard. The voice model hears how it went, so that it goes on."""
        for_task, kind = getattr(self, "_task_question", None) is not None, (self.pending_programmatic or {}).get("kind", "screen")
        out = await self.handle_physical_confirm(approved)
        if for_task or self._active_session is None:
            return
        words = (f"User approved the pending {kind} action. Result: {str(out)[:1500]}. Continue with the original goal." if approved else
                 f"User denied the pending {kind} action. Do not repeat it; continue the task another way or ask the user.")
        try:
            await self._active_session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=words)]), turn_complete=True)
        except Exception as exc:  # noqa: BLE001 - the step itself is done
            logger.warning("Could not tell the model about the answer: %s", exc)

    async def handle_physical_confirm(self, approved: bool) -> Any:
        running = getattr(self, "_task_question", None)
        if running is not None:
            running["answer"] = bool(approved)
            running["answered"].set()
            return "answered"
        if self.pending_programmatic is not None:
            prog = self.pending_programmatic
            self.pending_programmatic = None
            self._question_over()
            if not approved:
                self._ui_state("listening", "Denied")
                self._ui_reply("All right, I won't.")
                return "denied"
            self._ui_state("acting", f"Approved {prog['kind']}")
            if prog["kind"] == "shell":
                ok, out = await asyncio.to_thread(
                    run_shell_command, prog["command"], prog["timeout_sec"], prog["cwd"]
                )
            elif prog["kind"] == "python":
                ok, out = await asyncio.to_thread(
                    run_python_script, prog["code"], prog["timeout_sec"], prog["cwd"]
                )
            else:
                ok, out = await asyncio.to_thread(
                    write_local_file, prog["path"], prog["content"], prog["append"]
                )
            self._ui_state("listening", "Done" if ok else "Error")
            self._ui_reply(f"{'OK' if ok else 'ERR'}: {out[:140]}")
            return f"{'OK' if ok else 'ERROR'}: {out}"
        if self._active_session is not None and self.pending_decision is not None:
            return await self._resolve_pending_confirmation(
                self._active_session, approved, 'Physical overlay button'
            )

    def cycle_execution_mode(self) -> str:
        order = ["drive", "background", "guide", "dry_run"]
        cur = getattr(self.bridge, "execution_mode", "drive")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "drive"
        self.bridge.execution_mode = nxt
        self.config.execution_mode = nxt
        self._ui_state("listening", f"Mode switched -> {nxt.upper()}")
        print(f"[Mode] Switched to {nxt.upper()}")
        return nxt

    async def _run_delegated_task(self, session: Any, goal: str, max_turns: int = 8) -> Dict[str, Any]:
        """Primary delegated execution via fast 1-step-at-a-time Decision 2 driver (fallback: streaming planner)."""
        if self._is_minecraft(goal):
            return await self._play_minecraft(goal)
        await self._stop_game_loop("A new task starts")  # two workers would fight over the mouse and the quota
        cancel = self._driver_cancel = threading.Event()  # this task's own: a stop meant for it cannot reach the next one
        if getattr(self.config, "enable_decision2_realtime", True) and getattr(self.config, "api_key", ""):
            try:
                from decision2_driver import Decision2Driver

                own_words = self.last_user_utterance if time.monotonic() - self._last_user_utterance_ts < 90.0 else ""
                self._begin_goal(goal)
                self._ui_state("acting", f"Decision2: {goal[:34]}")
                if hasattr(self.bridge, "leave_own_overlay"):
                    await asyncio.to_thread(self.bridge.leave_own_overlay)
                prepared = self.predictor.take(goal) if self.predictor is not None else None
                driver = Decision2Driver(
                    bridge=self.bridge,
                    api_key=self.config.api_key,
                    api_keys=list(getattr(self.config, "api_keys", ()) or ()),
                    decision2_model=getattr(self.config, "decision2_model", "gemini-decision-2"),
                    escalation_model=getattr(self.config, "planner_model", "gemini-3.1-flash-lite"),
                    max_steps=max(6, min(40, int(max_turns) * 3)),
                    trajectory_log_dir=getattr(self.config, "trajectory_log_dir", "logs/trajectories"),
                    omniparser_url=getattr(self.config, "omniparser_url", ""),
                    local_grounder_url=getattr(self.config, "local_grounder_url", ""),
                    local_grounder_model=getattr(self.config, "local_grounder_model", ""),
                    openrouter_api_key=getattr(self.config, "openrouter_api_key", ""),
                    openrouter_vision_model=getattr(self.config, "openrouter_vision_model", "nvidia/nemotron-3.5-super-vl:free"),
                    confirm_action=self._ask_person,
                    programs=bool(getattr(self.config, "plan_programs", False)),
                    explore_apps=bool(getattr(self.config, "explore_apps", False)),
                )
                driver.user_words = own_words if looks_like_task(own_words) else ""
                driver.prepared = prepared
                epoch = self._goal_epoch
                self._driver = driver
                try:
                    res = await asyncio.to_thread(
                        driver.run_goal,
                        goal,
                        lambda: self.stop_event.is_set() or cancel.is_set(),  # every way of stopping sets one of them
                        self.is_steering_paused,
                    )
                finally:
                    self._driver = None
                    self._driver_ended_at = time.monotonic()
                    if epoch == self._goal_epoch:  # otherwise the user has asked for something new meanwhile
                        self._takeover_since = 0.0
                        self.goal_active = False
                        self._goal_epoch += 1
                        if self.human_guard is not None:
                            self.human_guard.set_watching(False)
                    driver.close()
                    self._predict_soon()
                self._ui_state(self._standby_state(), "Done" if res.done else "Stopped")
                late = [t for t, _ in driver._take_steers()]  # said while the last step ran: nobody has acted on it yet
                return {
                    "status": "DONE" if res.done else "INCOMPLETE",
                    **({"user_said_meanwhile": late, "note": "Act on user_said_meanwhile now."} if late else {}),
                    "end_reason": res.end_reason,
                    "reason": res.reason,
                    **({"unconfirmed": "Tell the user it looks finished, and exactly what could not be confirmed."} if res.verdict == "unsure" else {}),
                    "steps": res.steps,
                    "elapsed_sec": res.elapsed_sec,
                    "recent_steps": [
                        f"S{s.step}[{s.source}]: {s.action} {s.target} ok={s.ok} chg={s.state_changed}"
                        for s in res.history[-6:]
                    ],
                }
            except Exception as exc:
                logger.warning("Decision2Driver delegation fallback to streaming planner: %s", exc)
        if self.streaming_planner is None:
            return {"status": "ERROR", "message": "System 2 planner is disabled."}
        self._begin_goal(goal)
        notes: List[str] = []
        completed_summary = ""
        for turn in range(1, max(1, min(20, max_turns)) + 1):
            if self.stop_event.is_set() or time.monotonic() < self._cancel_cooldown_until or not self.goal_active:
                return {"status": "STOPPED", "turns": turn - 1, "steps": notes[-6:]}
            snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
            self.latest_snapshot = snap
            app_note_blk = self.app_notes.format_for_window(snap.window_title)
            self._ui_state("acting", f"Planner turn {turn}/{max_turns}...")
            lines = await self.streaming_planner.plan_next_lines(goal, snap, notes, app_notes_block=app_note_blk)
            if not lines:
                break
            for line in lines:
                if self.stop_event.is_set() or time.monotonic() < self._cancel_cooldown_until or not self.goal_active:
                    return {"status": "STOPPED", "turns": turn, "steps": notes[-6:]}
                parsed = parse_planner_command_line(line)
                if parsed is None:
                    continue
                kind, payload = parsed
                if kind == "done":
                    completed_summary = str(payload)
                    self.goal_active = False
                    if self.human_guard is not None:
                        self.human_guard.set_watching(False)
                    return {"status": "DONE", "summary": completed_summary, "turns": turn, "steps": notes[-8:]}
                if kind in {"browser_click_dom", "browser_type_dom"}:
                    dom_client = getattr(self.bridge, "browser_dom", None)
                    if dom_client is None:
                        continue
                    if kind == "browser_click_dom":
                        ok, msg = await asyncio.to_thread(dom_client.click_dom_element, payload["dom_id"], snap.window_title)
                    else:
                        ok, msg = await asyncio.to_thread(dom_client.type_dom_element, payload["dom_id"], payload["text"], True, payload["press_enter"], snap.window_title)
                    notes.append(f"turn {turn}: {line} -> {'OK' if ok else 'ERR'} ({msg[:60]})")
                    await asyncio.sleep(0.25)
                    break  # Re-observe after DOM action
                if kind == "obs":
                    res = await self._run_decisions_and_execute(session, payload)
                    st = res.get("status", "")
                    notes.append(f"turn {turn}: {line} -> {st}")
                    if st in {"NO_EFFECT", "FAILED", "NOT_FOUND_SKIPPED", "NEEDS_USER_CONFIRMATION"}:
                        break  # Re-observe & adapt on next turn
                    # Stop streaming turn after big screen change so planner re-observes fresh frame
                    if self.latest_snapshot and self.latest_snapshot.frame_diff_ratio >= 0.06:
                        break
        return {"status": "COMPLETED_TURNS", "turns": max_turns, "steps": notes[-8:]}

    # --- Minecraft: the agent's own game window, where the skills can read the world ---
    def _is_minecraft(self, goal: str, mode: str = "") -> bool:
        from game_tasks import is_minecraft_goal

        if is_minecraft_goal(goal):
            return True
        # "now build a tower" while the game window is the one being played
        return mode == "realtime_3d" and self.play_session is not None and self.play_session.gb is not None and "minecraft" in (
            (self.latest_snapshot.window_title if self.latest_snapshot else "") or "").lower()

    async def _stop_game_loop(self, reason: str) -> None:
        """End a running game loop and wait until its last skill has let go of the keys."""
        c = self.realtime_controller
        if c.is_running:
            c.stop(reason)
        if not c.skill_idle.is_set():
            await asyncio.to_thread(c.skill_idle.wait, 10.0)

    async def _play_minecraft(self, goal: str, minutes: float = 15.0) -> Dict[str, Any]:
        """Open (or go on in) the agent's own Minecraft window and let the game agent play there with its skills."""
        from game_tasks import MANAGER_MODELS, PlaySession

        c = self.realtime_controller
        if c.is_running and self.play_session is not None and c.game_skills is not None and c.game_skills is self.play_session.skills:
            # The voice model sometimes asks twice for the same game: carry on, do not start over.
            result = {"status": "ALREADY_PLAYING"} if similarity(goal, c.memory.goal) >= 0.6 else c.start(goal=goal)
            result["message"] = "The game agent is playing already. Do nothing for this game; use steer_autonomous_mode for changes."
            return result
        await self._stop_game_loop("A new game task starts")
        cancel = self._driver_cancel = threading.Event()
        self._begin_goal(goal)
        self._ui_state("acting", "Opening Minecraft")
        if self.play_session is None:
            self.play_session = PlaySession(
                self.bridge, self.human_guard,
                hands_off=lambda: self.realtime_controller._stop_event.is_set() or bool(self._manual_paused),
            )
        ok, note = await asyncio.to_thread(self.play_session.ensure)
        self.goal_active = False  # from here the game loop owns the task, not the step-by-step watchdog
        if cancel.is_set() or self.stop_event.is_set():
            return {"status": "STOPPED", "message": "The user stopped it while the game was opening."}
        if not ok:
            return {"status": "ERROR", "message": note}
        logger.info("Minecraft: %s.", note)
        c.game_skills = self.play_session.skills
        c.manager_models = MANAGER_MODELS
        result = c.start(goal=goal, mode="realtime_3d", max_minutes=minutes)
        self._watch_autonomous()
        result["message"] = (
            f"{note}. The game agent is playing now, by itself, and you will be told when it has finished. Say so in one short "
            "sentence. Do not click, type or delegate anything for this game: use steer_autonomous_mode for what the user "
            "says meanwhile and stop_autonomous_mode to end it."
        )
        return result

    def _watch_autonomous(self) -> None:
        """When the game loop that was just started ends, record it and tell the user."""
        c = self.realtime_controller
        task, t0 = c._task, time.monotonic()
        if task is None:
            return

        async def watch() -> None:
            await asyncio.wait({task})
            if c._task is not task or self.stop_event.is_set():
                return  # a newer game task took over
            mem = c.memory
            done = any(str(m).startswith("DONE") for m in mem.milestones)
            c.motor.stop()
            if self.human_guard is not None and self._driver is None:
                self.human_guard.set_watching(False)
            stopped = c.last_stop_reason
            log_outcome(
                Path(self.config.trajectory_log_dir).parent / "outcomes.jsonl", route="game", goal=mem.goal, claimed_done=done,
                end_reason="done" if done else "cancelled" if stopped else "ended", reason=stopped or "; ".join(map(str, mem.milestones[-2:])),
                steps=mem.ticks, elapsed_sec=round(time.monotonic() - t0, 1),
            )
            self._ui_state(self._standby_state(), "Done" if done else "Stopped")
            if not stopped:
                did = "; ".join(str(m)[:110] for m in mem.milestones[-4:]) or "nothing it could confirm"
                await self._tell_model(
                    f"The game agent has {'finished the goal' if done else 'ended WITHOUT finishing the goal'}: {mem.goal[:200]!r}. What it did: "
                    f"{did}. Tell the user in one short, honest sentence. Do not start anything.")
            self._predict_soon()

        self._autonomous_watch = asyncio.create_task(watch())

    # --- being ready before the request arrives ---
    def _prepare_for(self, text: str, snapshot: ScreenSnapshot) -> None:
        """The user just asked for this: plan its first step now, while the voice model is still deciding what to do."""
        if self.predictor is not None and looks_like_task(text) and not self._is_minecraft(text):
            self.predictor.prepare(text, snapshot)

    def _predict_soon(self, delay: float = 6.0) -> None:
        """After a task, or at the start: guess the next requests and plan their first step, if nothing else is going on."""
        if self.predictor is None or self._loop is None or self.stop_event.is_set():
            return

        async def later() -> None:
            await asyncio.sleep(delay)
            snap = self.latest_snapshot
            if snap is None or self._hands_busy() or self.goal_active or self._action_lock.locked() or self.stop_event.is_set():
                return
            await asyncio.to_thread(self.predictor.refresh, snap)

        if self._predict_task is not None:
            self._predict_task.cancel()
        self._predict_task = self._loop.create_task(later())

    async def send_user_text(self, text: str) -> None:
        """Handle a typed message from the floating overlay Type bar (or CLI) identically to voice."""
        cmd = (text or "").strip()
        if not cmd:
            return
        print(f"[User (text)] {cmd}")
        self._ui_user(cmd)
        low = cmd.lower()
        if low in {"quit", "exit"}:
            self.request_stop()
            return
        if low in {"/rec", "/record"}:
            await self.trigger_toggle_record()
            return
        if low == "/play":
            await self.trigger_play_workflow()
            return
        if low.startswith("/mode "):
            m = low.split(" ", 1)[1].strip()
            if m in {"drive", "background", "guide", "dry_run"}:
                self.bridge.execution_mode = m
                self.config.execution_mode = m
                self._ui_reply(f"Execution mode set to {m.upper()}.")
                print(f"[Mode] Set to {m.upper()}")
            return
        if low == "/timings":
            tbl = self.telemetry.format_summary_table()
            print(tbl)
            self._ui_reply("Printed 6-clock latency table in terminal.")
            return
        if low == "/notes":
            print("[App Notes]", self.app_notes.list_all())
            self._ui_reply(f"Saved notes for {len(self.app_notes.list_all())} app(s) (see terminal).")
            return
        if low.startswith("/note add ") and "|" in cmd:
            body = cmd[len("/note add "):]
            app_k, rule_t = body.split("|", 1)
            msg = self.app_notes.add_note(app_k, rule_t)
            self._ui_reply(msg)
            print(f"[App Notes] {msg}")
            return
        if low.startswith("/note clear "):
            msg = self.app_notes.clear_app(cmd[len("/note clear "):])
            self._ui_reply(msg)
            print(f"[App Notes] {msg}")
            return
        if low.startswith("/task ") and self._active_session is not None:
            t_goal = cmd[len("/task "):].strip()
            res = await self._run_delegated_task(self._active_session, t_goal)
            self._ui_reply(f"Planner finished: {res.get('status')} {res.get('summary', '')}".strip())
            return

        if self._asking() and _yes_or_no(cmd) is not None:
            await self.answer_question(bool(_yes_or_no(cmd)))
            return

        # Freefall-style ~1ms Instant Command Grammar (zero LLM round-trip!)
        # Not while something is running: the words are then a stop, or meant for the running task.
        if (self._hands_busy() or self.goal_active) and self._is_stop(cmd):
            self._record_user_utterance(cmd, force_activate=False)
            self.clear_user_steering()
            self._ui_reply("Stopped.")
            if self._active_session is not None:
                await self._tell_model(f"The user typed {cmd!r}. The running work has been stopped. Do nothing more until they ask.")
            return
        if await self._dog_request(cmd):
            return
        instant_obs = None if self._hands_busy() else self.instant_parser.parse(cmd)
        if instant_obs is not None and self._active_session is not None:
            t0 = time.monotonic()
            res = await self._run_decisions_and_execute(self._active_session, instant_obs)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._ui_reply(f"⚡ {instant_obs.screen_summary} ({dt_ms:.0f}ms, {res.get('status')})")
            print(f"[Instant {dt_ms:.0f}ms] {instant_obs.screen_summary} -> {res.get('status')}")
            return
        if self._active_session is None:
            self._ui_reply("Waiting for Gemini 4 Live session to connect...")
            return
        if self._is_stop(cmd):
            self._record_user_utterance(cmd, force_activate=False)
            self.clear_user_steering()
            self._ui_reply("Stopped.")
            await self._active_session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=f"USER SAID STOP: '{cmd}'. Do not execute any further actions; confirm stopped.")],
                ),
                turn_complete=True,
            )
            return

        is_question = is_plain_question(cmd)
        new_start = self._hands_busy() and stops_then_asks(cmd)  # "stop that and open Notepad"
        if new_start:
            self._driver_cancel.set()
            await self._stop_game_loop(f"User said: {cmd[:60]}")
        elif self._driver is not None and not is_question:
            # A delegated task is running and the voice model waits for its result: the words go straight to the worker.
            self._pass_on(cmd)
            self._takeover_since = 0.0  # typing to the agent is not using the PC for something else
            if self.human_guard is not None:
                self.human_guard.clear_takeover()
            self.clear_user_steering()
            self._ui_reply("Got it. I'll follow that from the next step.")
            print("[Steering] Passed to the running task.")
            return
        if self.human_guard is not None:
            self.human_guard.clear_takeover()
        self._takeover_since = 0.0
        game_goal = self.realtime_controller.memory.goal if self.realtime_controller.is_running else ""
        self._record_user_utterance(cmd, force_activate=not is_question and not game_goal)
        if hasattr(self.bridge, "leave_own_overlay"):
            await asyncio.to_thread(self.bridge.leave_own_overlay)
        snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
        self.latest_snapshot = snap
        if not game_goal:
            self._prepare_for(cmd, snap)
        await self._active_session.send_realtime_input(
            video=types.Blob(data=snap.som_jpeg_bytes, mime_type="image/jpeg")
        )
        plan_banner = self.plan_manager.format_compact_banner(snap)
        prefix = "User asked:" if is_question else "Execute this request immediately using tools (do NOT just say you will do it):"
        payload = (
            f"{prefix} {cmd}\n\n"
            + (f"(A game agent is playing right now; its goal: {game_goal[:160]!r}. If this request is about that game, pass it on "
               "with steer_autonomous_mode; if it is something else, just do it.)\n\n" if game_goal else "")
            + (f"{plan_banner}\n\n" if plan_banner else "")
            + snap.compact_element_table()
        )
        await self._active_session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=payload)]),
            turn_complete=True,
        )

    def _record_user_utterance(self, text: str, force_activate: bool = False) -> None:
        """Record what the user said. Only cancels on stop words; does NOT blindly start watchdog on chatter."""
        cleaned = text.strip()
        if not cleaned:
            return
        self.last_user_utterance = cleaned
        self._last_user_utterance_ts = time.monotonic()
        if self.workflow_recorder is not None and self.workflow_recorder.is_recording:
            self.workflow_recorder.append_narration(cleaned)
            return
        if self._is_stop(cleaned):
            self._calm_dog()
            if self._hands_busy() or self.goal_active:
                self._last_stop = (time.monotonic(), f"You told me to stop ({cleaned[:60]!r}).")
            # The game loop too: it used to play on until the voice model called stop_autonomous_mode, and that call was
            # dropped because the user had just said stop.
            if self.realtime_controller.is_running:
                self.realtime_controller.stop(f"User said: {cleaned[:60]}")
            self._driver_cancel.set()
            self._takeover_since = 0.0
            self._drop_question()
            if self.goal_active:
                logger.info("Goal cancelled by user: %r", cleaned)
                self._spawn_reflection(outcome="CANCELLED_BY_USER", user_feedback=cleaned)
            self.goal_active = False
            self._goal_epoch += 1
            self._cancel_cooldown_until = time.monotonic() + 4.5
            self.plan_manager.cancel_plan(reason=f"User said: {cleaned}")
            self.deduplicator.clear()
            if self.overlay is not None:
                self.overlay.set_plan_status("Cancelled by user")
            self._cancel_watchdog()
            return
        if force_activate or looks_like_task(cleaned):
            self._cancel_cooldown_until = 0.0  # a new request after "stop" is wanted now, not after the cooldown
        if force_activate:
            self._begin_goal(cleaned)

    def _is_stop(self, text: str) -> bool:
        busy = self._hands_busy() or self.goal_active
        task = self.realtime_controller.memory.goal if self.realtime_controller.is_running else self.goal
        return is_stop(text, busy=busy, task=str(task or ""))

    def _begin_goal(self, goal_text: str) -> None:
        self.goal = goal_text.strip() or self.last_user_utterance or "Active user request"
        self.goal_active = True
        self.goal_step_count = 0
        self._empty_nudges = 0
        self._goal_attempts.clear()
        self._goal_had_friction = False
        self._consecutive_no_effect = 0
        self._mark_done_rejections = 0
        if hasattr(self, "state_compactor"):
            self.state_compactor.reset(self.goal)
        self._goal_epoch += 1
        self._takeover_since = 0.0
        self._cancel_watchdog()
        if self.human_guard is not None:
            self.human_guard.clear_takeover()
            self.human_guard.set_watching(True)
        logger.info("Task started: %r", self.goal)

    def _playbook_hint(self, snapshot: Optional[ScreenSnapshot]) -> str:
        if self.system2 is None:
            return ""
        win_title = snapshot.window_title if snapshot else ""
        return self.system2.memory.format_prompt_block(win_title, self.goal, limit=5)

    def _spawn_reflection(self, outcome: str, user_feedback: str = "") -> None:
        if self.goal:
            log_outcome(
                Path(self.config.trajectory_log_dir).parent / "outcomes.jsonl",
                route="live",
                goal=self.goal,
                claimed_done=outcome == "DONE",
                end_reason="done" if outcome == "DONE" else "cancelled",
                reason=user_feedback or outcome,
                steps=self.goal_step_count,
            )
        if self.system2 is None or not self.goal:
            return
        if not self._goal_had_friction and not user_feedback and len(self._goal_attempts) < 2:
            return
        win_title = self.latest_snapshot.window_title if self.latest_snapshot else ""
        attempts_copy = list(self._goal_attempts)
        goal_copy = self.goal

        async def _bg() -> None:
            lessons = await self.system2.reflect_and_learn(
                goal=goal_copy,
                window_title=win_title,
                attempts=attempts_copy,
                outcome=outcome,
                user_feedback=user_feedback,
            )
            if lessons:
                self._ui_state("listening", f"Learned rule -> {lessons[0].app_key}")

        asyncio.create_task(_bg())

    def _cancel_watchdog(self) -> None:
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        self._watchdog_task = None

    def _schedule_watchdog(self, session: Any) -> None:
        """Only fires when a real PC task is active (triggered by an action tool or --goal)."""
        self._cancel_watchdog()
        if (
            not self.goal_active
            or self.stop_event.is_set()
            or self.pending_decision is not None
            or self._action_lock.locked()
        ):
            return
        if self.goal_step_count >= self.max_goal_steps or self._empty_nudges >= 2:
            self.goal_active = False
            return
        self._watchdog_task = asyncio.create_task(self._watchdog_nudge(session))

    async def _watchdog_nudge(self, session: Any) -> None:
        try:
            await asyncio.sleep(1.6)
            if (
                not self.goal_active
                or self.stop_event.is_set()
                or self.pending_decision is not None
                or self._action_lock.locked()
            ):
                return
            self._empty_nudges += 1
            snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
            self.latest_snapshot = snapshot
            await session.send_realtime_input(
                video=types.Blob(data=snapshot.som_jpeg_bytes, mime_type="image/jpeg")
            )
            recent = "\n".join(self._goal_attempts[-5:]) or "None yet."
            nudge_text = (
                f"TASK CHECK (step {self.goal_step_count}/{self.max_goal_steps}): Goal = '{self.goal}'.\n"
                f"Recent steps:\n{recent}\n\n"
                f"{snapshot.compact_element_table()}\n\n"
                "If complete, call mark_done. Otherwise call the next single tool."
            )
            logger.info("Watchdog check #%d for active task %r...", self._empty_nudges, self.goal)
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=nudge_text)]),
                turn_complete=True,
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug("Watchdog nudge skipped (%s)", exc)

    @staticmethod
    def _fallback_generalize(session: RecordedSession) -> GeneralizedWorkflow:
        """Deterministic fallback workflow builder when System 2 is disabled or unavailable."""
        steps: List[GeneralizedStep] = []
        apps: List[str] = []
        for ev in session.events:
            if ev.kind in {"start", "stop"}:
                continue
            if ev.window_title and ev.window_title not in apps:
                apps.append(ev.window_title)
            step_no = len(steps) + 1
            if ev.kind in {"click", "double_click", "right_click"}:
                hint = ev.control_label or f"({ev.x_norm}, {ev.y_norm})"
                steps.append(
                    GeneralizedStep(
                        step_number=step_no,
                        intent=f"{ev.kind} on {hint}",
                        action_hint="click_ui",
                        target_app=ev.window_title,
                        target_control_hint=ev.control_label,
                        value_template="" if ev.control_label else f"{ev.x_norm},{ev.y_norm}",
                        verification_check="Target control responds or screen updates.",
                    )
                )
            elif ev.kind == "type":
                steps.append(
                    GeneralizedStep(
                        step_number=step_no,
                        intent=f"Type {ev.text!r}",
                        action_hint="type_text",
                        target_app=ev.window_title,
                        target_control_hint=ev.control_label,
                        value_template=ev.text,
                        verification_check="Typed text appears in the input field.",
                    )
                )
            elif ev.kind == "hotkey":
                combo = "+".join(ev.keys)
                steps.append(
                    GeneralizedStep(
                        step_number=step_no,
                        intent=f"Press shortcut {combo}",
                        action_hint="press_hotkey",
                        target_app=ev.window_title,
                        value_template=combo,
                        verification_check="Shortcut action completes.",
                    )
                )
            elif ev.kind == "drag":
                steps.append(
                    GeneralizedStep(
                        step_number=step_no,
                        intent=f"Drag from ({ev.x_norm},{ev.y_norm}) to ({ev.to_x_norm},{ev.to_y_norm})",
                        action_hint="drag_mouse",
                        target_app=ev.window_title,
                        value_template=f"{ev.x_norm},{ev.y_norm}->{ev.to_x_norm},{ev.to_y_norm}",
                        verification_check="Dragged element or stroke appears.",
                    )
                )
        return GeneralizedWorkflow(
            id=f"recorded_task_{int(time.time())}",
            name=f"Recorded Task ({apps[0][:20]})" if apps else "Recorded Task",
            summary=f"Recorded sequence of {len(steps)} user actions.",
            parameters=[],
            steps=steps,
            apps_used=apps[:5],
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            raw_events_count=session.meaningful_event_count,
        )

    async def trigger_toggle_record(self) -> None:
        """Start or stop recording user actions; on stop, generalize with System 2 and save to memory/workflows.json."""
        if self.workflow_recorder is None:
            logger.warning("WorkflowRecorder is not initialized.")
            return

        if not self.workflow_recorder.is_recording:
            self.goal_active = False
            self._goal_epoch += 1
            self._cancel_watchdog()
            self.workflow_recorder.start()
            if self.overlay is not None:
                self.overlay.set_recording(True, 0)
            self._ui_state("recording", "Recording actions... click ■ STOP or F9 when done")
            self._ui_reply("Recording your screen & actions — perform your task, then press ■ STOP or F9.")
            print("[Recorder] [REC] Recording started. Perform your task, then click [STOP] or press F9.")
            return

        # Stopping recording -> generalize!
        session = await asyncio.to_thread(self.workflow_recorder.stop)
        if self.overlay is not None:
            self.overlay.set_recording(False, 0)
        if session is None or session.meaningful_event_count == 0:
            self._ui_state("listening", "Recording empty — nothing captured")
            self._ui_reply("No actions were captured. Try clicking ● REC again and performing the task.")
            print("[Recorder] No meaningful actions captured.")
            return

        self._ui_state("learning", f"Generalizing {session.meaningful_event_count} actions...")
        self._ui_reply(f"Analyzing {session.meaningful_event_count} actions & {len(session.keyframes)} keyframes...")
        print(
            f"[Recorder] ■ Stopped ({session.meaningful_event_count} actions, {len(session.keyframes)} keyframes). "
            "Generalizing workflow..."
        )

        wf: Optional[GeneralizedWorkflow] = None
        if self.system2 is not None:
            wf = await self.system2.generalize_workflow(session)
        if wf is None:
            wf = self._fallback_generalize(session)

        saved = self.workflow_library.save_workflow(wf)
        if self.overlay is not None:
            self.overlay.set_workflow_ready(saved.name)
        param_desc = ", ".join(f"{p.name}={p.example_value!r}" for p in saved.parameters) or "none"
        msg = f"Learned '{saved.name}' ({len(saved.steps)} steps). Press ▶ PLAY / F10 or ask me to automate it!"
        self._ui_state("listening", f"Saved workflow: {saved.name}")
        self._ui_reply(msg)
        print(f"[Workflow Learned] {saved.name} (id={saved.id}) | {len(saved.steps)} steps | params: {param_desc}")
        for st in saved.steps:
            print(f"   {st.step_number}. [{st.action_hint}] {st.intent}")

        # Let Gemini 4 Live know immediately so voice commands like "run that for X" work seamlessly
        if self._active_session is not None:
            try:
                note = (
                    "[SYSTEM NOTE — DO NOT EXECUTE YET] The user just recorded and generalized a new workflow:\n"
                    f"- id: {saved.id}\n"
                    f"- name: {saved.name}\n"
                    f"- summary: {saved.summary}\n"
                    f"- parameters: {param_desc}\n"
                    "Wait for the user to press Play or ask you to run it (optionally with new parameter values). "
                    f"Do not run any tools yet; briefly acknowledge in 1 short sentence that you learned '{saved.name}'."
                )
                await self._active_session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=note)]),
                    turn_complete=True,
                )
            except Exception as exc:
                logger.debug("Could not announce learned workflow to Live session: %s", exc)

    async def trigger_play_workflow(
        self,
        workflow_ref: str = "",
        overrides: Optional[Dict[str, Any]] = None,
        extra_instruction: str = "",
    ) -> None:
        """Execute a saved generalized workflow immediately through Gemini 4 Live + Decisions Model."""
        if self.workflow_recorder is not None and self.workflow_recorder.is_recording:
            self._ui_reply("Stop recording first (■ STOP or F9) before pressing ▶ PLAY.")
            return

        wf = self.workflow_library.find(workflow_ref)
        if wf is None:
            self._ui_state("listening", "No recorded workflow yet — click ● REC")
            self._ui_reply("No recorded workflow saved yet. Click ● REC (or press F9) to teach me one first.")
            print("[Workflow] No saved workflow found.")
            return

        if self._active_session is None:
            self._ui_reply("Waiting for Gemini 4 Live session to connect...")
            return

        plan_prompt = self.workflow_library.build_execution_prompt(
            workflow=wf,
            overrides=overrides,
            extra_instruction=extra_instruction,
        )
        self._begin_goal(f"Automate workflow: {wf.name}")
        self._ui_state("acting", f"Automating: {wf.name}")
        self._ui_reply(f"Automating '{wf.name}' ({len(wf.steps)} generalized steps)...")
        print(f"[Workflow Play] Executing '{wf.name}' ({len(wf.steps)} steps)...")

        snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
        self.latest_snapshot = snapshot
        await self._active_session.send_realtime_input(
            video=types.Blob(data=snapshot.som_jpeg_bytes, mime_type="image/jpeg")
        )
        pb = self._playbook_hint(snapshot)
        full_prompt = (
            plan_prompt
            + (f"\n\n{pb}" if pb else "")
            + f"\n\nCurrent screen:\n{snapshot.compact_element_table()}"
        )
        await self._active_session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=full_prompt)]),
            turn_complete=True,
        )

    def _build_live_config(self) -> types.LiveConnectConfig:
        # gemini-4-live rejects FunctionResponse.scheduling (1007) and stalls emitting tool calls
        # when tools are marked NON_BLOCKING. Always declare BLOCKING tools for instant execution.
        use_non_blocking = False
        cfg_kwargs: Dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "system_instruction": SYSTEM_INSTRUCTION,
            "tools": _build_tools(use_non_blocking=use_non_blocking),
            "proactivity": types.ProactivityConfig(
                proactive_audio=True,
                proactive_video=False,
            ),
            "realtime_input_config": types.RealtimeInputConfig(
                turn_coverage="TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO",
            ),
            "context_window_compression": types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow(),
            ),
            "session_resumption": types.SessionResumptionConfig(
                handle=self._resumption_handle,
            ),
            "speech_config": types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.config.voice_name
                    )
                )
            ),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if self.config.voice_mode:
            cfg_kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()
        if self.config.thinking_level != "minimal":
            logger.info("Using thinking_level=%s with BLOCKING tools for reliable execution.", self.config.thinking_level)
        return types.LiveConnectConfig(**cfg_kwargs)

    async def run(self, initial_goal: str) -> None:
        if initial_goal.strip():
            self._record_user_utterance(initial_goal, force_activate=True)
        loop = self._loop = asyncio.get_running_loop()
        self._start_stdin_reader()
        self._predict_soon(delay=20.0)
        audio_io: Optional[AudioIO] = self._external_audio_io
        if self.config.voice_mode:
            try:
                if audio_io is None:
                    audio_io = AudioIO(loop)
                audio_io.start()
            except Exception as exc:  # noqa: BLE001 - no microphone, or Windows doesn't allow it: typing still works
                logger.warning("No microphone (%s). Going on with typed requests only.", exc)
                app_link.tell("problem", kind="mic", text="I can't use the microphone, so please type to me. Check that it is plugged in "
                              "and that Windows lets desktop apps use it (Settings, Privacy, Microphone).")
                audio_io = self._external_audio_io = None
                self.config.voice_mode = False

        try:
            while not self.stop_event.is_set():
                live_config = self._build_live_config()
                logger.info(
                    "Connecting to %s (thinking=%s, voice=%s, dry_run=%s)...",
                    self.config.model,
                    self.config.thinking_level,
                    self.config.voice_mode,
                    self.config.dry_run,
                )
                try:
                    async with self.client.aio.live.connect(
                        model=self.config.model,
                        config=live_config,
                    ) as session:
                        await self._run_session(session, audio_io)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    if self.stop_event.is_set():
                        break
                    err_str = str(exc)
                    kind, words = connection_problem(err_str)
                    app_link.tell("problem", kind=kind, text=words)
                    if self._next_live_key(err_str):
                        await self._rest(1.0 if self._live_key_i else 30.0)  # all keys tried: wait before the next round
                        continue
                    if "1007" in err_str or "1008" in err_str:
                        logger.error("Fatal Live API config/auth error: %s", exc)
                        break
                    logger.error("Live session disconnected (%s). Reconnecting in 2s...", exc)
                    await self._rest(2.0)
        finally:
            self._cancel_watchdog()
            if audio_io is not None:
                await audio_io.stop()
            if self.predictor is not None:
                self.predictor.close()
            if self.play_session is not None:
                await self._stop_game_loop("The agent is closing")
                await asyncio.to_thread(self.play_session.close)
            self.bridge.close()

    def _next_live_key(self, err: str) -> bool:
        """The voice connection was refused for quota: go on with the next key. False when that is not the reason."""
        keys = list(getattr(self.config, "api_keys", ()) or ())
        low = err.lower()
        if len(keys) < 2 or not any(k in low for k in ("quota", "resource_exhausted", "429", "rate limit")):
            return False
        self._live_key_i = (self._live_key_i + 1) % len(keys)
        logger.warning("Voice connection: this key is out of quota; going on with key %d.", self._live_key_i + 1)
        self.client = genai.Client(api_key=keys[self._live_key_i], http_options={"api_version": "v1beta"})
        self._resumption_handle = None  # a session belongs to the key that opened it
        return True

    async def _run_session(self, session: Any, audio_io: Optional[AudioIO]) -> None:
        self._active_session = session
        snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
        self.latest_snapshot = snapshot
        self._last_sent_cursor_px = snapshot.cursor_px
        await session.send_realtime_input(
            video=types.Blob(data=snapshot.som_jpeg_bytes, mime_type="image/jpeg")
        )
        logger.info(
            "Screen feed active: sent initial frame (%d KB, %dx%d, %d UIA elements, window='%s').",
            len(snapshot.som_jpeg_bytes) // 1024,
            snapshot.width,
            snapshot.height,
            len(snapshot.elements),
            snapshot.window_title,
        )
        if self._hands_busy() or self._action_lock.locked():
            # Reconnected in the middle of a task: it is still running. Asking for it again would do it twice.
            logger.info("Reconnected while a task is running; it goes on.")
        elif self.goal_active and self.goal:
            pb = self._playbook_hint(snapshot)
            prompt = (
                f"Execute this Windows task: {self.goal}\n\n"
                + (f"{pb}\n\n" if pb else "")
                + f"{snapshot.compact_element_table()}"
            )
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=prompt)]),
                turn_complete=True,
            )

        tasks = [
            asyncio.create_task(self._screen_stream_loop(session), name="screen_stream"),
            asyncio.create_task(self._receive_loop(session, audio_io), name="receive_loop"),
            asyncio.create_task(self._cli_input_loop(session), name="cli_input"),
        ]
        if audio_io is not None:
            tasks.append(asyncio.create_task(self._mic_stream_loop(session, audio_io), name="mic_stream"))

        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._active_session = None
        self._cancel_watchdog()
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, asyncio.CancelledError):
                raise exc

    def _cursor_moved_significantly(self, curr_px: Optional[Tuple[int, int]]) -> bool:
        if curr_px is None or self._last_sent_cursor_px is None:
            return False
        dx = abs(curr_px[0] - self._last_sent_cursor_px[0])
        dy = abs(curr_px[1] - self._last_sent_cursor_px[1])
        return dx >= 12 or dy >= 12

    async def _screen_stream_loop(self, session: Any) -> None:
        while not self.stop_event.is_set():
            try:
                busy = self._hands_busy()
                await asyncio.wait_for(
                    self._force_frame_event.wait(),
                    # While a delegated task or a game loop works, it takes its own pictures; each one here would hold the
                    # capture and the controls reader for 0.3-1 s and make it wait.
                    timeout=(5.0 if busy else self.config.active_frame_interval_sec if self.goal_active
                             else self.config.frame_poll_interval_sec),
                )
                forced = True
                self._force_frame_event.clear()
            except asyncio.TimeoutError:
                forced = False

            if self.workflow_recorder is not None and self.workflow_recorder.is_recording:
                continue
            try:
                snapshot, diff_ratio = await asyncio.to_thread(self.bridge.capture_snapshot, passive=True)
            except Exception as exc:
                logger.warning("Screen capture error: %s", exc)
                await asyncio.sleep(0.5)
                continue

            prev_hash = self.latest_snapshot.dom_hash if self.latest_snapshot else ""
            cursor_moved = self._cursor_moved_significantly(snapshot.cursor_px)
            self.latest_snapshot = snapshot

            if forced or cursor_moved or diff_ratio >= self.config.frame_diff_threshold or snapshot.dom_hash != prev_hash:
                self._last_sent_cursor_px = snapshot.cursor_px
                await session.send_realtime_input(
                    video=types.Blob(data=snapshot.som_jpeg_bytes, mime_type="image/jpeg")
                )

    async def _mic_stream_loop(self, session: Any, audio_io: AudioIO) -> None:
        while not self.stop_event.is_set():
            try:
                pcm_chunk = await asyncio.wait_for(audio_io.mic_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            await session.send_realtime_input(
                audio=types.Blob(data=pcm_chunk, mime_type="audio/pcm;rate=16000")
            )

    def _start_stdin_reader(self) -> None:
        """One reader for the whole run. A blocked `input()` per connection kept the program from ending and swallowed the
        first line typed after a reconnect. "quit" (typed, or written by the launcher's Stop) works in every state."""
        loop = self._loop

        def hand_over(line: Optional[str]) -> None:
            try:
                loop.call_soon_threadsafe(self._stdin_lines.put_nowait, line)
            except RuntimeError:
                pass  # the program is ending

        def read() -> None:
            buf = b""
            try:
                raw = sys.stdin.buffer.raw  # unbuffered: a reader blocked on the buffer's lock breaks Python's shutdown
                while True:
                    data = raw.read(4096)
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        one, buf = buf.split(b"\n", 1)
                        line = one.decode("utf-8", errors="replace").strip()
                        if line.lower() in {"quit", "exit"}:
                            loop.call_soon_threadsafe(self.request_stop)
                            return
                        hand_over(line)
            except Exception as exc:  # noqa: BLE001 - started without a console
                logger.debug("No typed input: %s", exc)
            if app_link.enabled():  # the app's window is gone: don't stay behind without it
                try:
                    loop.call_soon_threadsafe(self.request_stop)
                except RuntimeError:
                    pass
            hand_over(None)

        threading.Thread(target=read, name="stdin", daemon=True).start()

    async def _cli_input_loop(self, session: Any) -> None:
        while not self.stop_event.is_set():
            line = await self._stdin_lines.get()
            if line is None:  # no console: typing goes through the dog's text box
                await self.stop_event.wait()
                return
            cmd = line.strip()
            if not cmd:
                continue
            low = cmd.lower()
            if low in {"quit", "exit"} or (low == "stop" and not (self.goal_active or self._hands_busy())):
                self.request_stop()
                return
            if low in {"rec", "record"}:
                asyncio.create_task(self.trigger_toggle_record())
                continue
            if low == "play":
                asyncio.create_task(self.trigger_play_workflow())
                continue
            if low == "workflows":
                wfs = self.workflow_library.list_workflows()
                if not wfs:
                    print("[Workflows] None saved yet. Press F9 or click ● REC to record a task.")
                else:
                    for wf in wfs:
                        pnames = ", ".join(p.name for p in wf.parameters) or "none"
                        print(f"  - {wf.id}: {wf.name} ({len(wf.steps)} steps, params: {pnames})")
                continue
            if self._asking() and _yes_or_no(cmd) is not None:
                await self.answer_question(bool(_yes_or_no(cmd)))
                continue

            # The same path as the dog's text box: stops, questions, a fresh picture, words for a running task.
            asyncio.create_task(self.send_user_text(cmd))

    # --- the dog himself ---
    def _calm_dog(self) -> None:
        if self.overlay is not None and hasattr(self.overlay, "calm"):
            self.overlay.calm()

    def about_yourself(self) -> Dict[str, Any]:
        """The agent's own state and controls, as they are now."""
        audio, now = self._external_audio_io, time.monotonic()
        ptt = bool(getattr(audio, "ptt_mode", False))
        why = ""
        if self._manual_paused:
            why = "You paused me with F6 or the Pause button. Press F6 again, or tell me to continue."
        elif self._takeover_since:
            why = f"You are using the mouse or keyboard, so I hold still. I go on when you have been still for {self.TAKEOVER_RESUME_SEC:.0f} seconds."
        working = self.realtime_controller.memory.goal if self.realtime_controller.is_running else self.goal if self._driver is not None or self.goal_active else ""
        mode = getattr(self.bridge, "execution_mode", "drive")
        stopped_at, stop_text = self._last_stop
        return {
            "working_on": str(working or "")[:200],
            "paused": bool(self._manual_paused or self._takeover_since),
            "paused_because": why,
            "last_stop": stop_text if stop_text and now - stopped_at < 900 else "",
            "mode": mode,
            "mode_means": dog_commands.MODES.get(str(mode), ""),
            "microphone": "off in this session" if audio is None else "muted" if audio.muted else "on while F8 is held" if ptt else "on",
            "speaks": "out loud and in a speech bubble" if getattr(audio, "speaker_enabled", False) else "in a speech bubble only",
            "on_screen": self.overlay.status() if self.overlay is not None else {"visible": False},
            "controls": dog_commands.controls(has_mic=audio is not None, ptt=ptt),
        }

    async def _dog_do(self, action: str, place: str = "", window: str = "", after: bool = False) -> Tuple[bool, str]:
        if action in {"pause", "resume"}:
            if self._manual_paused != (action == "pause"):
                self.toggle_manual_pause()
            return True, "Paused. Press F6 or say 'continue' to go on." if action == "pause" else "Going on."
        if action in {"mute", "unmute"}:
            audio = self._external_audio_io
            if audio is None:
                return False, "The microphone is off in this session. You can type to me."
            audio.set_muted(action == "mute")
            self._ui_state("muted" if action == "mute" else self._standby_state())
            return True, "Muted. Press F8 or click me when I should listen again." if action == "mute" else "I'm listening."
        if self.overlay is None:
            return False, "I'm not shown on the screen in this session."
        return await asyncio.to_thread(self.overlay.ask, action, place, window, after)

    async def _dog_request(self, text: str, spoken: bool = False) -> bool:
        """Do what is asked of the dog himself, at once and without a model. False: the words are about something else.

        Spoken words also reach the voice model, which then calls dog_action for the same thing: `_dog_recent` keeps it from
        being done twice, whoever is first."""
        busy = self._hands_busy() or self.goal_active
        hidden = self.overlay is not None and self.overlay.status().get("visible") is False
        wanted = dog_commands.parse(text, busy=busy, paused=self._manual_paused, hidden=hidden)
        topic = "" if wanted or spoken else dog_commands.topic_asked(text)  # spoken questions: the voice answers
        now, said = time.monotonic(), ""
        if topic:
            said = dog_commands.answer(topic, self.about_yourself())
        elif not wanted:
            return False
        elif spoken and self._dog_heard[0] == text.strip().lower() and now - self._dog_heard[1] < 5.0:
            return True  # the same words, seen again
        for i, command in enumerate(wanted):
            at, by = self._dog_recent.pop(command, (0.0, ""))
            if spoken and by == "model" and now - at < 4.0:
                continue
            ok, words = await self._dog_do(*command, after=i > 0)
            if not ok:
                said = words
                break
            said = said or words
            if spoken:
                self._dog_recent[command] = (now, "user")
        if spoken:
            self._dog_heard = (text.strip().lower(), now)
        if self._hands_busy():  # talking to the dog is not using the PC for something else: the task goes on
            self._takeover_since = 0.0
            if self.human_guard is not None:
                self.human_guard.clear_takeover()
            self.clear_user_steering()
        print(f"[Dog] {text.strip()} -> {said}")
        if not spoken or self._driver is not None:  # otherwise the voice model says something itself
            self._ui_reply(said)
        if not spoken and self._active_session is not None:
            try:  # so that it knows what "go back there" means later; it does not answer
                await self._active_session.send_client_content(turns=types.Content(role="user", parts=[types.Part(
                    text=f"[SYSTEM NOTE] The user typed {text.strip()!r}. Already handled; you (the dog) answered: {said!r}. Nothing to do.")]), turn_complete=False)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Note to the voice model not sent: %s", exc)
        return True

    def _user_asked_for(self, what: str) -> bool:
        said = set(dog_commands._words(self.last_user_utterance).split()) if time.monotonic() - self._last_user_utterance_ts < 90.0 else set()
        return bool(said & _ASKS_FOR.get(what, set()))

    async def _own_tool(self, name: str, args: Dict[str, Any], after: bool = False) -> Dict[str, Any]:
        """dog_action, about_yourself and own_setting."""
        if name == "about_yourself":
            tricks = [a for a in DOG_ACTIONS if a not in {"show", "wake", "trick"}]
            return {"status": "OK", **self.about_yourself(), "tricks_and_moves": tricks}
        if name == "dog_action":
            command = (str(args.get("action") or ""), str(args.get("place") or ""), str(args.get("window") or ""))
            at, by = self._dog_recent.pop(command, (0.0, ""))
            if by == "user" and time.monotonic() - at < 10.0:
                return {"status": "DONE", "message": "You are already doing it."}
            ok, said = await self._dog_do(*command, after=after)
            if ok:
                self._dog_recent[command] = (time.monotonic(), "model")
            return {"status": "DONE" if ok else "NOT_DONE", "message": said}
        setting, value = str(args.get("setting") or ""), str(args.get("value") or "")
        if setting == "mode" and value in dog_commands.MODES:
            now_mode = getattr(self.bridge, "execution_mode", "drive")
            if _MODE_POWER[value] > _MODE_POWER.get(now_mode, 3) and not self._user_asked_for(value):
                return {"status": "NOT_DONE", "message": f"Only the user can give you more control. Ask them to say '{value} mode'."}
            self.bridge.execution_mode = self.config.execution_mode = value
            print(f"[Mode] Set to {value.upper()}")
            return {"status": "DONE", "message": f"{value}: {dog_commands.MODES[value]}."}
        if setting not in {"paused", "microphone"} or value not in {"on", "off"}:
            return {"status": "NOT_DONE", "message": "There is no such setting."}
        if (setting == "microphone" or value == "off") and not self._user_asked_for(setting):
            return {"status": "NOT_DONE", "message": "The user did not ask for that. Ask them first."}
        ok, said = await self._dog_do({"paused": {"on": "pause", "off": "resume"}, "microphone": {"on": "unmute", "off": "mute"}}[setting][value])
        return {"status": "DONE" if ok else "NOT_DONE", "message": said}

    def _pass_on(self, text: str, spoken: bool = False) -> None:
        """Give the user's words to the task that is running."""
        self._driver.steer(text, spoken=spoken)
        self._passed_on = [(t, w) for t, w in self._passed_on if time.monotonic() - t < 600.0] + [(time.monotonic(), text)]

    async def _on_heard(self, buf: List[str]) -> None:
        """Act on speech as soon as it goes quiet, without waiting for the voice model.

        While a delegated task runs, the voice model is waiting for its result and says nothing, so a spoken "stop" used to
        be noticed only after the task had finished. `buf` is the receive loop's: what is handled here is taken out of it."""
        try:
            await asyncio.sleep(0.45)
            text = "".join(buf).strip()
            if not text:
                return
            if await self._dog_request(text, spoken=True):
                if self._driver is not None:
                    buf.clear()  # not for the task that is running
                return
            if self._is_stop(text):
                self._calm_dog()
            if self._is_stop(text) and (self._hands_busy() or self.goal_active):
                buf.clear()
                print(f"[User] {text}")
                self._ui_user(text)
                self._record_user_utterance(text, force_activate=False)
                self._ui_reply("Stopped.")
                return
            await asyncio.sleep(0.35)
            text = "".join(buf).strip()
            if not looks_like_task(text):
                return
            if self._hands_busy() and stops_then_asks(text):  # "stop that and open Notepad": the voice model does the rest
                self._driver_cancel.set()
                await self._stop_game_loop(f"User said: {text[:60]}")
            elif self._driver is not None:
                buf.clear()
                print(f"[User] {text}")
                self._pass_on(text, spoken=True)
            elif not self._hands_busy() and self.latest_snapshot is not None:
                self._prepare_for(text, self.latest_snapshot)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("Speech check skipped: %s", exc)

    async def _receive_loop(self, session: Any, audio_io: Optional[AudioIO]) -> None:
        transcript_buf: List[str] = []
        in_tx_buf: List[str] = []
        app_link.tell("ready", voice=bool(getattr(self.config, "voice_mode", True)))
        self._ui_state(self._standby_state(), "Live voice + screen active" if getattr(self.config, "voice_mode", True) else "")

        while not self.stop_event.is_set():
            got_message = False
            try:
                async for message in session.receive():
                    got_message = True
                    if self.stop_event.is_set():
                        return

                    resumption = getattr(message, "session_resumption_update", None)
                    if resumption and getattr(resumption, "new_handle", None):
                        self._resumption_handle = resumption.new_handle

                    if getattr(message, "go_away", None):
                        logger.info("Received GoAway signal; reconnecting smoothly with resumption handle.")
                        return

                    server_content = getattr(message, "server_content", None)
                    if server_content:
                        if getattr(server_content, "interrupted", False):
                            self._cancel_watchdog()
                            if audio_io is not None:
                                audio_io.clear_playback()
                            self._ui_state("listening", "Listening...")

                        in_tx = getattr(server_content, "input_transcription", None)
                        if in_tx and getattr(in_tx, "text", None):
                            self._cancel_watchdog()
                            self.note_user_steering("talking", hold_sec=1.0)  # _on_heard decides within 0.8 s
                            in_tx_buf.append(in_tx.text)
                            self._ui_user("".join(in_tx_buf))
                            if self._heard_check is not None:
                                self._heard_check.cancel()
                            self._heard_check = asyncio.create_task(self._on_heard(in_tx_buf))

                        out_tx = getattr(server_content, "output_transcription", None)
                        if out_tx and getattr(out_tx, "text", None):
                            if in_tx_buf:
                                spoken = "".join(in_tx_buf).strip()
                                print(f"[User] {spoken}")
                                self._ui_user(spoken)
                                self._record_user_utterance(spoken, force_activate=False)
                                in_tx_buf.clear()
                            transcript_buf.append(out_tx.text)
                            self._ui_state("speaking")
                            self._ui_reply("".join(transcript_buf), append=False)

                        if getattr(server_content, "turn_complete", False):
                            if in_tx_buf:
                                spoken = "".join(in_tx_buf).strip()
                                print(f"[User] {spoken}")
                                self._ui_user(spoken)
                                self._record_user_utterance(spoken, force_activate=False)
                                in_tx_buf.clear()
                            if transcript_buf:
                                full_reply = "".join(transcript_buf).strip()
                                print(f"[Gemini 4 Live] {full_reply}")
                                self._ui_reply(full_reply, append=False)
                                transcript_buf.clear()
                            if self.pending_decision is None and not self._action_lock.locked():
                                self._ui_state(self._standby_state())
                            self._schedule_watchdog(session)

                        model_turn = getattr(server_content, "model_turn", None)
                        if model_turn and getattr(model_turn, "parts", None):
                            for part in model_turn.parts:
                                if getattr(part, "text", None):
                                    print(f"[Gemini 4 Live] {part.text}")
                                    self._ui_reply(part.text, append=False)
                                inline_data = getattr(part, "inline_data", None)
                                if inline_data and inline_data.data and audio_io is not None:
                                    self._ui_state("speaking")
                                    await audio_io.play_pcm(inline_data.data)

                    tool_call = getattr(message, "tool_call", None)
                    if tool_call and getattr(tool_call, "function_calls", None):
                        self._cancel_watchdog()
                        self._empty_nudges = 0
                        if in_tx_buf:
                            spoken = "".join(in_tx_buf).strip()
                            print(f"[User] {spoken}")
                            self._ui_user(spoken)
                            self._record_user_utterance(spoken, force_activate=False)
                            in_tx_buf.clear()
                        asyncio.create_task(self._handle_tool_calls(session, tool_call.function_calls))
            except Exception as exc:
                if self.stop_event.is_set() or "1000" in str(exc):
                    return
                raise

            if not got_message:
                return

    def _clamp_norm(self, val: Any, axis: str = "x") -> Optional[int]:
        if val is None:
            return None
        v = int(round(float(val)))
        if v > 1000:
            snap = self.latest_snapshot
            denom = (snap.width if axis == "x" else snap.height) if snap is not None else (1920 if axis == "x" else 1080)
            v = int(round((v / float(max(1, denom))) * 1000.0))
        return max(0, min(1000, v))

    def _tool_to_observation(self, name: str, args: Dict[str, Any]) -> LiveObservation:
        if name == "launch_app":
            app = str(args.get("app_or_url", "")).strip()
            return LiveObservation(
                screen_summary=f"Launching {app}",
                suggested_action=ActionType.LAUNCH_APP,
                app_or_url=app,
                target_description=app,
                confidence=0.95,
            )
        if name == "focus_window":
            title = str(args.get("window_title", "")).strip()
            return LiveObservation(
                screen_summary=f"Focusing window {title}",
                suggested_action=ActionType.FOCUS_WINDOW,
                window_title_query=title,
                target_description=title,
                confidence=0.95,
            )
        if name == "close_window":
            title = str(args.get("window_title", "")).strip()
            return LiveObservation(
                screen_summary=f"Closing window(s) matching {title}",
                suggested_action=ActionType.CLOSE_WINDOW,
                window_title_query=title,
                close_all_matches=bool(args.get("close_all_matches", False)),
                target_description=title,
                confidence=0.95,
            )
        if name == "minimize_window":
            title = str(args.get("window_title", "")).strip()
            return LiveObservation(
                screen_summary=f"Minimizing {title}",
                suggested_action=ActionType.MINIMIZE_WINDOW,
                window_title_query=title,
                target_description=title,
                confidence=0.95,
            )
        if name == "maximize_window":
            title = str(args.get("window_title", "")).strip()
            return LiveObservation(
                screen_summary=f"Maximizing {title}",
                suggested_action=ActionType.MAXIMIZE_WINDOW,
                window_title_query=title,
                target_description=title,
                confidence=0.95,
            )
        if name == "click_ui":
            ctype = str(args.get("click_type", "click"))
            action = ActionType(ctype) if ctype in {"click", "double_click", "right_click"} else ActionType.CLICK
            el_id = args.get("element_id")
            return LiveObservation(
                screen_summary=f"{action.value} on {args.get('label', '')}",
                suggested_action=action,
                candidate_element_ids=[int(el_id)] if el_id is not None and int(el_id) > 0 else [],
                target_description=str(args.get("label", "")),
                x_norm=int(args["x_norm"]) if args.get("x_norm") is not None else None,
                y_norm=int(args["y_norm"]) if args.get("y_norm") is not None else None,
                confidence=0.90,
            )
        if name == "move_mouse":
            return LiveObservation(
                screen_summary=f"Hovering {args.get('label', 'target')}",
                suggested_action=ActionType.MOVE,
                x_norm=int(args["x_norm"]),
                y_norm=int(args["y_norm"]),
                target_description=str(args.get("label", "")),
                confidence=0.92,
            )
        if name == "type_text":
            el_id = args.get("element_id")
            return LiveObservation(
                screen_summary=f"Typing into {args.get('label', 'focused field')}",
                suggested_action=ActionType.TYPE,
                candidate_element_ids=[int(el_id)] if el_id is not None and int(el_id) > 0 else [],
                target_description=str(args.get("label", "")),
                x_norm=int(args["x_norm"]) if args.get("x_norm") is not None else None,
                y_norm=int(args["y_norm"]) if args.get("y_norm") is not None else None,
                text_to_type=str(args.get("text", "")),
                clear_first=bool(args.get("clear_first", False)),
                press_enter=bool(args.get("press_enter", False)),
                confidence=0.92,
            )
        if name == "press_hotkey":
            raw_keys = args.get("keys")
            if raw_keys is None:
                raw_keys = args.get("key") or args.get("hotkey") or args.get("shortcut") or args.get("combination")
            if isinstance(raw_keys, str):
                keys = [p.strip() for p in re.split(r"[+,]", raw_keys) if p.strip()]
            elif raw_keys is None:
                keys = []
            else:
                keys = [str(k).strip() for k in raw_keys if str(k).strip()]
            return LiveObservation(
                screen_summary=f"Pressing hotkey {'+'.join(keys)}",
                suggested_action=ActionType.HOTKEY,
                hotkey=keys,
                target_description="+".join(keys),
                confidence=0.92,
            )
        if name == "scroll_screen":
            return LiveObservation(
                screen_summary="Scrolling screen",
                suggested_action=ActionType.SCROLL,
                scroll_delta=int(args.get("delta", -450)),
                x_norm=int(args["x_norm"]) if args.get("x_norm") is not None else None,
                y_norm=int(args["y_norm"]) if args.get("y_norm") is not None else None,
                confidence=0.90,
            )
        if name == "drag_mouse":
            return LiveObservation(
                screen_summary="Dragging mouse",
                suggested_action=ActionType.DRAG,
                x_norm=self._clamp_norm(args.get("from_x_norm"), "x"),
                y_norm=self._clamp_norm(args.get("from_y_norm"), "y"),
                drag_to_x_norm=self._clamp_norm(args.get("to_x_norm"), "x"),
                drag_to_y_norm=self._clamp_norm(args.get("to_y_norm"), "y"),
                confidence=0.90,
            )
        if name == "mark_done":
            return LiveObservation(
                screen_summary=str(args.get("summary", "Goal completed")),
                suggested_action=ActionType.DONE,
                is_goal_complete=True,
                confidence=0.98,
            )
        raise ValueError(f"Unsupported action tool: {name}")

    async def _handle_tool_calls(self, session: Any, function_calls: List[Any]) -> None:
        """Strictly serialized execution via _action_lock with a turn-fence so parallel calls never fire into a changed window/modal."""
        t_called = time.monotonic()
        # What concerns only the dog himself needs neither the screen nor the mouse: at once, also after a "stop".
        own = [fc for fc in function_calls if fc.name in _OWN_TOOLS]
        responses: List[types.FunctionResponse] = []
        for i, fc in enumerate(own):
            result = await self._own_tool(fc.name, dict(fc.args or {}), after=i > 0)
            logger.info("Own tool: %s(%s) -> %s", fc.name, fc.args, result.get("status"))
            responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))
        function_calls = [fc for fc in function_calls if fc.name not in _OWN_TOOLS]
        if own and not function_calls:
            if self.goal_active and self._driver is None and self.goal_step_count == 0:
                self.goal_active = False  # the request was about the dog: there is no task on the PC to go on with
                if self.human_guard is not None:
                    self.human_guard.set_watching(False)
            await self._send_tool_results(session, responses)
            return
        async with self._action_lock:
            if hasattr(self.bridge, "adopt_snapshot"):  # act on (and measure changes from) the picture the model saw last
                await asyncio.to_thread(self.bridge.adopt_snapshot, self.latest_snapshot)
            turn_start_win = self.latest_snapshot.window_title if self.latest_snapshot else ""
            turn_start_modal = getattr(self.latest_snapshot, "modal_dialog_title", "") if self.latest_snapshot else ""
            turn_fence_reason = ""
            _mutating_tools = {
                "click_ui", "type_text", "press_hotkey", "scroll_screen", "drag_mouse",
                "launch_app", "focus_window", "close_window", "minimize_window", "maximize_window",
                "run_action_batch", "queue_actions", "browser_click_dom", "browser_type_dom",
                "browser_navigate", "bezier_drag_mouse", "modifier_scroll",
            }
            for fc in function_calls:
                name = fc.name
                args = dict(fc.args or {})
                logger.info("Tool call: %s(%s)", name, args)

                if turn_fence_reason and (name in _mutating_tools or name == "mark_done"):
                    logger.info("Turn-fence skipped queued tool call %s: %s", name, turn_fence_reason)
                    responses.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=name,
                            response={
                                "status": "REOBSERVE_REQUIRED",
                                "message": f"Skipped queued '{name}' because {turn_fence_reason}. Look at the latest screenshot/elements before acting.",
                                "active_window": self.latest_snapshot.window_title if self.latest_snapshot else "",
                                "modal_dialog": getattr(self.latest_snapshot, "modal_dialog_title", "") if self.latest_snapshot else "",
                            },
                        )
                    )
                    continue

                if name in _mutating_tools:
                    while (getattr(self, "_manual_paused", False) or self._takeover_holds()) and not self.stop_event.is_set():
                        await asyncio.sleep(0.1)  # the person is using the mouse or keyboard
                if time.monotonic() < self._cancel_cooldown_until and name not in {
                    "mark_done", "list_recorded_workflows", "stop_autonomous_mode", "cancel_plan",
                }:
                    logger.info("Dropped in-flight tool call %s due to recent user STOP command.", name)
                    responses.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=name,
                            response={
                                "status": "CANCELLED_BY_USER",
                                "message": "User just said STOP. Do not execute any more actions until a new command is given.",
                            },
                        )
                    )
                    continue

                if name in _mutating_tools and self.realtime_controller.is_running:
                    # Both would use the same mouse and keyboard.
                    responses.append(types.FunctionResponse(id=fc.id, name=name, response={
                        "status": "GAME_AGENT_RUNNING",
                        "message": "The game agent is using the mouse and keyboard. If the user wants something about the game, call "
                                   "steer_autonomous_mode. If they want something else done now, call stop_autonomous_mode first, then do it.",
                    }))
                    continue

                try:
                    if name == "inspect_cursor_area":
                        zoom_jpeg, cursor_label = await asyncio.to_thread(self.bridge.capture_cursor_zoom_jpeg)
                        if zoom_jpeg:
                            await session.send_realtime_input(
                                video=types.Blob(data=zoom_jpeg, mime_type="image/jpeg")
                            )
                        result = {
                            "status": "OK",
                            "element_under_cursor": cursor_label or "Unknown (check zoomed image)",
                            "note": "Sent a 4x magnified crop around the cursor. Use element_under_cursor + zoomed image to answer accurately.",
                        }
                    elif name == "confirm_pending_action":
                        want_approve = bool(args.get("approved", False))
                        last_u_ts = float(getattr(self, "_last_user_utterance_ts", 0.0))
                        pend_ts = float(getattr(self, "_pending_decision_ts", 0.0))
                        if want_approve and pend_ts > 0.0 and last_u_ts <= pend_ts:
                            logger.warning("Blocked model self-approval of pending confirmation (no new user utterance since prompt).")
                            result = {
                                "status": "REJECTED_SELF_APPROVAL",
                                "message": "You cannot approve your own pending action. Ask the user to say 'yes' or click Approve.",
                            }
                        elif getattr(self, "_task_question", None) is not None or self.pending_programmatic is not None:
                            result = {"status": "ANSWERED", "result": str(await self.handle_physical_confirm(want_approve))[:3000]}
                        else:
                            result = await self._resolve_pending_confirmation(
                                session=session,
                                approved=want_approve,
                                note=str(args.get("user_note", "")),
                            )
                    elif name in {"browser_click_dom", "browser_type_dom", "browser_navigate", "browser_read_page"}:
                        dom_client = getattr(self.bridge, "browser_dom", None)
                        win_t = self.latest_snapshot.window_title if self.latest_snapshot else ""
                        if dom_client is None:
                            result = {"status": "ERROR", "message": "Browser DOM bridge is disabled."}
                        elif name == "browser_read_page":
                            max_c = int(args.get("max_chars", 3500) or 3500)
                            ok, page_data = await asyncio.to_thread(dom_client.read_page_text, max_c, win_t)
                            result = {"status": "OK", **page_data} if ok else {"status": "ERROR", **page_data}
                        else:
                            if not self.goal_active:
                                self._begin_goal(self.last_user_utterance or f"{name}({args})")
                            self.goal_step_count += 1
                            self._ui_state("acting", f"DOM: {name}")
                            if name == "browser_click_dom":
                                ok, msg = await asyncio.to_thread(
                                    dom_client.click_dom_element,
                                    int(args["dom_id"]),
                                    win_t,
                                    bool(args.get("double_click", False)),
                                )
                            elif name == "browser_type_dom":
                                ok, msg = await asyncio.to_thread(
                                    dom_client.type_dom_element,
                                    int(args["dom_id"]),
                                    str(args.get("text", "")),
                                    bool(args.get("clear_first", True)),
                                    bool(args.get("press_enter", False)),
                                    win_t,
                                )
                            else:
                                nav_url = str(args.get("url", "")).strip()
                                ok, msg = await asyncio.to_thread(
                                    dom_client.navigate,
                                    nav_url,
                                    win_t,
                                )
                                if not ok and nav_url:
                                    # Seamless fallback: open URL via WindowsBridge instead of burning a turn on ERROR
                                    obs_nav = LiveObservation(
                                        screen_summary=f"Fallback navigate to {nav_url}",
                                        suggested_action=ActionType.LAUNCH_APP,
                                        app_or_url=nav_url,
                                        confidence=0.95,
                                    )
                                    result = await self._run_decisions_and_execute(session, obs_nav)
                                    responses.append(types.FunctionResponse(id=fc.id, name=name, response=result))
                                    logger.info("Tool response ready: %s (launch_app fallback) -> status=%s", name, result.get("status"))
                                    continue
                            await asyncio.sleep(0.28)
                            post_snap, post_diff = await asyncio.to_thread(self.bridge.capture_snapshot)
                            self.latest_snapshot = post_snap
                            await session.send_realtime_input(
                                video=types.Blob(data=post_snap.som_jpeg_bytes, mime_type="image/jpeg")
                            )
                            self._goal_attempts.append(f"step {self.goal_step_count}: {name}({args}) -> {'OK' if ok else 'ERR'}: {msg[:80]}")
                            result = {
                                "status": "EXECUTED" if ok else "ERROR",
                                "message": msg,
                                "active_window": post_snap.window_title,
                                "browser_url": post_snap.browser_url,
                                "elements": post_snap.compact_element_table(),
                                "next_instruction": "Inspect the updated DOM & screen. Continue or call mark_done if complete.",
                            }
                    elif name == "press_key_sequence":
                        seq_keys = [str(k) for k in (args.get("keys") or []) if str(k).strip()]
                        interval_ms = int(args.get("interval_ms", 55) or 55)
                        if not self.goal_active:
                            self._begin_goal(self.last_user_utterance or f"Key sequence {seq_keys[:4]}")
                        self.goal_step_count += 1
                        self._ui_state("acting", f"Keys: {' '.join(seq_keys[:5])}")
                        snap_before = self.latest_snapshot
                        t_exec0 = time.monotonic()
                        ok, msg = await asyncio.to_thread(
                            self.bridge.execute_key_sequence, seq_keys, interval_ms, snap_before
                        )
                        exec_ms = (time.monotonic() - t_exec0) * 1000.0
                        t_set0 = time.monotonic()
                        if self.config.adaptive_settle and hasattr(self.bridge, "wait_for_change"):
                            await asyncio.to_thread(self.bridge.wait_for_change, 0.30, 0.04, 0.05)
                        else:
                            await asyncio.sleep(0.18)
                        settle_ms = (time.monotonic() - t_set0) * 1000.0
                        prof = detect_execution_profile(snap_before)
                        post_snap, _ = await asyncio.to_thread(
                            self.bridge.capture_snapshot, (prof == "canvas_game")
                        )
                        self.latest_snapshot = post_snap
                        await session.send_realtime_input(
                            video=types.Blob(data=post_snap.som_jpeg_bytes, mime_type="image/jpeg")
                        )
                        changed = snapshots_differ(snap_before, post_snap) if snap_before else True
                        st_str = "EXECUTED" if (ok and changed) else ("NO_EFFECT" if ok else "FAILED")
                        self.telemetry.record(
                            action="key_sequence",
                            target=",".join(seq_keys[:6]),
                            status=st_str,
                            observation_ms=0.0,
                            decision_ms=0.0,
                            inference_ms=0.0,
                            dispatch_ms=exec_ms,
                            app_response_ms=settle_ms,
                        )
                        result = {
                            "status": st_str,
                            "note": msg,
                            "state_changed": changed,
                            "profile": prof,
                            "elements": post_snap.compact_element_table(),
                        }
                    elif name == "run_shell_command":
                        cmd_str = str(args.get("command", "") or "").strip()
                        timeout_s = int(args.get("timeout_sec", 15) or 15)
                        cwd_str = str(args.get("cwd", "") or "").strip()
                        tier, reason = classify_shell_command(cmd_str)
                        if tier == SafetyTier.BLOCK:
                            result = {"status": "BLOCKED", "reason": reason}
                        elif tier == SafetyTier.CONFIRM and approvals.command_needs_yes(cmd_str, self._wanted()):
                            self._pending_decision_ts = time.monotonic()
                            self.pending_programmatic = {
                                "kind": "shell",
                                "command": cmd_str,
                                "timeout_sec": timeout_s,
                                "cwd": cwd_str,
                            }
                            self._ui_state("confirm", f"Shell: {cmd_str[:40]}")
                            result = {
                                "status": "NEEDS_USER_CONFIRMATION",
                                "proposed_action": "run_shell_command",
                                "command": cmd_str,
                                "reason": reason,
                                "instruction": "Ask the user in one short sentence. They can say yes or no, or click it. Then call confirm_pending_action.",
                            }
                        else:
                            t_sh0 = time.monotonic()
                            ok, out = await asyncio.to_thread(run_shell_command, cmd_str, timeout_s, cwd_str)
                            sh_ms = (time.monotonic() - t_sh0) * 1000.0
                            self.telemetry.record(
                                action="shell",
                                target=cmd_str[:60],
                                status="EXECUTED" if ok else "FAILED",
                                dispatch_ms=sh_ms,
                            )
                            self._goal_attempts.append(f"shell('{cmd_str[:45]}') -> {'OK' if ok else 'ERR'}")
                            result = {"status": "EXECUTED" if ok else "ERROR", "output": out}
                    elif name == "read_local_file":
                        fpath = str(args.get("path", "") or "").strip()
                        max_c = int(args.get("max_chars", 8000) or 8000)
                        t_rf0 = time.monotonic()
                        ok, out = await asyncio.to_thread(read_local_file, fpath, max_c)
                        self.telemetry.record(
                            action="read_file",
                            target=fpath[:60],
                            status="EXECUTED" if ok else "FAILED",
                            dispatch_ms=(time.monotonic() - t_rf0) * 1000.0,
                        )
                        result = {"status": "EXECUTED" if ok else "ERROR", "content": out}
                    elif name == "write_local_file":
                        fpath = str(args.get("path", "") or "").strip()
                        content_s = str(args.get("content", "") or "")
                        append_b = bool(args.get("append", False))
                        tier, reason = classify_file_path(fpath, write=True)
                        if tier == SafetyTier.BLOCK:
                            result = {"status": "BLOCKED", "reason": reason}
                        elif tier == SafetyTier.CONFIRM and not append_b and (approvals.level() == "careful" or not approvals.keep_copy(fpath)):
                            self._pending_decision_ts = time.monotonic()
                            self.pending_programmatic = {
                                "kind": "write_file",
                                "path": fpath,
                                "content": content_s,
                                "append": append_b,
                            }
                            self._ui_state("confirm", f"Overwrite: {fpath[-36:]}")
                            result = {
                                "status": "NEEDS_USER_CONFIRMATION",
                                "proposed_action": "write_local_file",
                                "path": fpath,
                                "reason": reason,
                                "instruction": "Ask the user in one short sentence. They can say yes or no, or click it. Then call confirm_pending_action.",
                            }
                        else:
                            t_wf0 = time.monotonic()
                            ok, out = await asyncio.to_thread(write_local_file, fpath, content_s, append_b)
                            self.telemetry.record(
                                action="write_file",
                                target=fpath[:60],
                                status="EXECUTED" if ok else "FAILED",
                                dispatch_ms=(time.monotonic() - t_wf0) * 1000.0,
                            )
                            result = {"status": "EXECUTED" if ok else "ERROR", "message": out}
                    elif name == "run_action_batch":
                        steps_list = _parse_steps_list(args.get("steps_json"))
                        if not steps_list:
                            result = {
                                "status": "ERROR",
                                "message": "run_action_batch received an empty or unparseable steps_json list.",
                            }
                            responses.append(types.FunctionResponse(id=fc.id, name=name, response=result))
                            logger.info("Tool response ready: %s -> status=%s", name, result["status"])
                            continue
                        steps_list = steps_list[:12]
                        if not self.goal_active and steps_list:
                            self._begin_goal(self.last_user_utterance or "Action batch")
                        batch_out = []
                        start_win = self.latest_snapshot.window_title if self.latest_snapshot else ""
                        for idx_s, st in enumerate(steps_list, 1):
                            if not isinstance(st, dict):
                                continue
                            if self.stop_event.is_set() or time.monotonic() < self._cancel_cooldown_until:
                                batch_out.append({"step": idx_s, "status": "CANCELLED_BY_USER"})
                                break
                            if self.human_guard is not None and getattr(self.human_guard, "takeover_active", False):
                                batch_out.append({"step": idx_s, "status": "PAUSED_HUMAN_TAKEOVER"})
                                break
                            act_name = str(st.get("action", "")).strip().lower()
                            if act_name == "wait":
                                ms = max(50, min(3000, int(st.get("ms", 250) or 250)))
                                await asyncio.sleep(ms / 1000.0)
                                batch_out.append({"step": idx_s, "action": "wait", "status": "EXECUTED"})
                                continue
                            if act_name in {"dom_click", "dom_type"}:
                                dom_c = getattr(self.bridge, "browser_dom", None)
                                cur_w = self.latest_snapshot.window_title if self.latest_snapshot else start_win
                                if dom_c is None:
                                    batch_out.append({"step": idx_s, "action": act_name, "status": "ERROR", "note": "DOM disabled"})
                                    break
                                if act_name == "dom_click":
                                    ok_d, msg_d = await asyncio.to_thread(dom_c.click_dom_element, int(st["dom_id"]), cur_w, False)
                                else:
                                    ok_d, msg_d = await asyncio.to_thread(
                                        dom_c.type_dom_element,
                                        int(st["dom_id"]),
                                        str(st.get("text", "")),
                                        bool(st.get("clear_first", True)),
                                        bool(st.get("press_enter", False)),
                                        cur_w,
                                    )
                                batch_out.append({"step": idx_s, "action": act_name, "status": "EXECUTED" if ok_d else "ERROR", "note": msg_d[:80]})
                                if not ok_d:
                                    break
                                await asyncio.sleep(0.12)
                                continue
                            tool_map = {
                                "click": "click_ui",
                                "click_ui": "click_ui",
                                "click_coordinate": "click_ui",
                                "click_at": "click_ui",
                                "double_click": "click_ui",
                                "right_click": "click_ui",
                                "type": "type_text",
                                "type_text": "type_text",
                                "hotkey": "press_hotkey",
                                "press_hotkey": "press_hotkey",
                                "press_key": "press_hotkey",
                                "scroll": "scroll_screen",
                                "scroll_screen": "scroll_screen",
                                "move": "move_mouse",
                                "move_mouse": "move_mouse",
                                "drag": "drag_mouse",
                                "drag_mouse": "drag_mouse",
                                "drag_mouse_normalized": "drag_mouse",
                            }
                            mapped = tool_map.get(act_name)
                            if not mapped:
                                batch_out.append({"step": idx_s, "action": act_name, "status": "SKIPPED"})
                                continue
                            norm_st = dict(st)
                            if act_name in {"double_click", "right_click"} and "click_type" not in norm_st:
                                norm_st["click_type"] = act_name
                            if norm_st.get("element_id") in (0, "0"):
                                norm_st.pop("element_id", None)
                            if mapped == "click_ui":
                                if "x" in norm_st and "x_norm" not in norm_st:
                                    norm_st["x_norm"] = norm_st["x"]
                                if "y" in norm_st and "y_norm" not in norm_st:
                                    norm_st["y_norm"] = norm_st["y"]
                            if mapped == "drag_mouse":
                                for short_k, full_k in (
                                    ("from_x", "from_x_norm"),
                                    ("from_y", "from_y_norm"),
                                    ("to_x", "to_x_norm"),
                                    ("to_y", "to_y_norm"),
                                    ("x1", "from_x_norm"),
                                    ("y1", "from_y_norm"),
                                    ("x2", "to_x_norm"),
                                    ("y2", "to_y_norm"),
                                ):
                                    if short_k in norm_st and full_k not in norm_st:
                                        norm_st[full_k] = norm_st[short_k]
                            obs_b = self._tool_to_observation(mapped, norm_st)
                            res_b = await self._run_decisions_and_execute(session, obs_b)
                            st_b = res_b.get("status", "ERROR")
                            batch_out.append({"step": idx_s, "action": act_name, "status": st_b, "note": str(res_b.get("note", ""))[:70]})
                            if st_b not in {"EXECUTED", "ALREADY_SELECTED", "DRY_RUN_SIMULATED"}:
                                break
                            # Pause batch after dialog-opening hotkeys (Ctrl+N/O/S/P) so the model handles any modal/prompt first
                            if mapped == "press_hotkey":
                                hk_low = {str(k).strip().lower() for k in (norm_st.get("keys") or [])}
                                if "ctrl" in hk_low and (hk_low & {"n", "o", "s", "p", "w"}):
                                    batch_out.append({"step": idx_s, "note": "Paused batch after file/dialog hotkey so any prompt/dialog is handled first."})
                                    break
                            if start_win and self.latest_snapshot and self.latest_snapshot.window_title != start_win and act_name in {"click", "hotkey"}:
                                batch_out.append({"step": idx_s, "note": f"Window changed to '{self.latest_snapshot.window_title}' — pausing batch for re-observation."})
                                break
                        post_snap = self.latest_snapshot
                        if post_snap is None:
                            post_snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                            self.latest_snapshot = post_snap
                        result = {
                            "status": "BATCH_FINISHED",
                            "completed_steps": len(batch_out),
                            "results": batch_out,
                            "active_window": post_snap.window_title,
                            "elements": post_snap.compact_element_table(),
                        }
                    elif name == "start_autonomous_mode":
                        a_goal = str(args.get("goal", "") or self.last_user_utterance or "Explore and play")
                        a_mode = str(args.get("mode", "realtime_3d") or "realtime_3d").strip().lower()
                        a_mins = float(args.get("max_minutes", 30.0) or 30.0)
                        if self._is_minecraft(a_goal, a_mode):
                            result = await self._play_minecraft(a_goal, a_mins)
                        else:
                            await self._stop_game_loop("A new task starts")
                            self.realtime_controller.game_skills = None
                            result = self.realtime_controller.start(goal=a_goal, mode=a_mode, max_minutes=a_mins)
                            self._watch_autonomous()
                    elif name == "steer_autonomous_mode":
                        hint = str(args.get("instruction", "") or "")
                        result = self.realtime_controller.steer(hint)
                    elif name == "stop_autonomous_mode":
                        reason = str(args.get("reason", "Stopped by user") or "Stopped by user")
                        result = self.realtime_controller.stop(reason=reason)
                    elif name == "run_python_script":
                        code_s = str(args.get("code", "") or "").strip()
                        timeout_s = int(args.get("timeout_sec", 15) or 15)
                        cwd_str = str(args.get("cwd", "") or "").strip()
                        tier, reason = classify_python_script(code_s)
                        if tier == SafetyTier.BLOCK:
                            result = {"status": "BLOCKED", "reason": reason}
                        elif tier == SafetyTier.CONFIRM and approvals.script_needs_yes(code_s):
                            self._pending_decision_ts = time.monotonic()
                            self.pending_programmatic = {
                                "kind": "python",
                                "code": code_s,
                                "timeout_sec": timeout_s,
                                "cwd": cwd_str,
                            }
                            self._ui_state("confirm", "Python file-write script")
                            result = {
                                "status": "NEEDS_USER_CONFIRMATION",
                                "proposed_action": "run_python_script",
                                "reason": reason,
                                "instruction": "Ask the user in one short sentence. They can say yes or no, or click it. Then call confirm_pending_action.",
                            }
                        else:
                            t_py0 = time.monotonic()
                            ok, out = await asyncio.to_thread(run_python_script, code_s, timeout_s, cwd_str)
                            self.telemetry.record(
                                action="python",
                                target=code_s.splitlines()[0][:60] if code_s else "script",
                                status="EXECUTED" if ok else "FAILED",
                                dispatch_ms=(time.monotonic() - t_py0) * 1000.0,
                            )
                            self._goal_attempts.append(f"python_script -> {'OK' if ok else 'ERR'}")
                            result = {"status": "EXECUTED" if ok else "ERROR", "output": out}
                    elif name == "discover_interface":
                        snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                        self.latest_snapshot = snap
                        win_rect = await asyncio.to_thread(self.bridge.get_foreground_window_rect)
                        if bool(args.get("active_probe", False)):
                            prof, findings = await asyncio.to_thread(
                                self.interface_mapper.active_micro_probe, self.bridge, snap, win_rect
                            )
                        else:
                            prof = await asyncio.to_thread(
                                self.interface_mapper.passive_discover, snap, win_rect
                            )
                            findings = ["Passive interface scan completed."]
                        self._last_discovered_app_key = prof.app_key
                        result = {
                            "status": "EXECUTED",
                            "profile": prof.to_compact_summary(),
                            "app_kind": prof.app_kind,
                            "discovered_hotkeys": prof.discovered_hotkeys,
                            "motion_bindings": prof.motion_bindings,
                            "findings": findings,
                        }
                    elif name == "save_learned_skill":
                        import json as _json
                        sk_name = str(args.get("name", "") or "").strip()
                        sk_desc = str(args.get("description", "") or sk_name).strip()
                        py_code = str(args.get("python_code", "") or "").strip()
                        steps_raw = str(args.get("steps_json", "") or "").strip()
                        app_k = normalize_app_key(
                            self.latest_snapshot.window_title if self.latest_snapshot else "desktop",
                            self.latest_snapshot.browser_url if self.latest_snapshot else "",
                        )
                        if py_code:
                            ok_s, msg_s, _ = self.skill_synthesizer.register_python_skill(sk_name, sk_desc, py_code, app_key=app_k)
                        else:
                            try:
                                parsed_steps = _json.loads(steps_raw) if steps_raw else []
                            except Exception:
                                parsed_steps = []
                            ok_s, msg_s, _ = self.skill_synthesizer.register_action_skill(sk_name, sk_desc, parsed_steps, app_key=app_k)
                        result = {"status": "EXECUTED" if ok_s else "ERROR", "message": msg_s}
                    elif name == "run_learned_skill":
                        import json as _json
                        sk_query = str(args.get("skill_name", "") or "").strip()
                        params_raw = str(args.get("params_json", "{}") or "{}")
                        try:
                            p_dict = _json.loads(params_raw)
                            if not isinstance(p_dict, dict):
                                p_dict = {}
                        except Exception:
                            p_dict = {}
                        sk = self.skill_synthesizer.get(sk_query) if sk_query else None
                        if sk is None:
                            app_k = normalize_app_key(
                                self.latest_snapshot.window_title if self.latest_snapshot else "desktop",
                                self.latest_snapshot.browser_url if self.latest_snapshot else "",
                            )
                            sk, _ = await asyncio.to_thread(
                                self.skill_synthesizer.match_skill,
                                self.goal or self.last_user_utterance,
                                app_k,
                                self.decision2,
                                self.latest_snapshot.som_jpeg_bytes if self.latest_snapshot else None,
                                self.latest_snapshot.window_title if self.latest_snapshot else "",
                            )
                        if sk is None:
                            result = {"status": "NOT_FOUND", "message": f"No learned skill matched '{sk_query}'."}
                        else:
                            inst = self.skill_synthesizer.instantiate(sk, p_dict)
                            if inst.kind == "python_worker":
                                tier, reason = classify_python_script(inst.python_code)
                                if tier == SafetyTier.BLOCK:
                                    result = {"status": "BLOCKED", "reason": reason}
                                elif tier == SafetyTier.CONFIRM and approvals.script_needs_yes(inst.python_code):
                                    self._pending_decision_ts = time.monotonic()
                                    self.pending_programmatic = {"kind": "python", "code": inst.python_code, "timeout_sec": 15, "cwd": ""}
                                    self._ui_state("confirm", f"Skill: {inst.name[:32]}")
                                    result = {"status": "NEEDS_USER_CONFIRMATION", "skill": inst.name, "reason": reason}
                                else:
                                    ok_p, out_p = await asyncio.to_thread(run_python_script, inst.python_code, 15, "")
                                    self.skill_synthesizer.record_outcome(sk.skill_id, ok_p)
                                    result = {"status": "EXECUTED" if ok_p else "ERROR", "skill": inst.name, "output": out_p}
                            else:
                                # Run action_batch steps
                                res_list = []
                                all_ok = True
                                for st in inst.steps:
                                    act_n = str(st.get("action", "")).lower()
                                    tmap = {"click": "click_ui", "type": "type_text", "hotkey": "press_hotkey", "scroll": "scroll_screen", "move": "move_mouse"}
                                    if act_n in tmap:
                                        rb = await self._run_decisions_and_execute(session, self._tool_to_observation(tmap[act_n], st))
                                        res_list.append(rb.get("status"))
                                        if rb.get("status") not in {"EXECUTED", "DRY_RUN_SIMULATED"}:
                                            all_ok = False
                                            break
                                self.skill_synthesizer.record_outcome(sk.skill_id, all_ok)
                                result = {"status": "EXECUTED" if all_ok else "PARTIAL", "skill": inst.name, "step_statuses": res_list}
                    elif name == "bezier_drag_mouse":
                        import json as _json
                        snap = self.latest_snapshot
                        if snap is None:
                            snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                            self.latest_snapshot = snap
                        try:
                            raw_pts = _json.loads(str(args.get("points_json", "[]") or "[]"))
                            pts_px = [snap.norm_to_screen_xy(int(p[0]), int(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
                        except Exception:
                            pts_px = []
                        ok_b, msg_b = await asyncio.to_thread(
                            self.bridge.execute_bezier_drag,
                            pts_px,
                            int(args.get("duration_ms", 420) or 420),
                            str(args.get("button", "left") or "left"),
                            [str(m) for m in (args.get("modifiers") or [])],
                            snap,
                        )
                        await asyncio.to_thread(self.bridge.wait_for_change, 0.30, 0.045, 0.06)
                        post_s, _ = await asyncio.to_thread(self.bridge.capture_snapshot, True)
                        self.latest_snapshot = post_s
                        await session.send_realtime_input(video=types.Blob(data=post_s.som_jpeg_bytes, mime_type="image/jpeg"))
                        result = {"status": "EXECUTED" if ok_b else "ERROR", "note": msg_b}
                    elif name == "modifier_scroll":
                        snap = self.latest_snapshot
                        x_px = y_px = None
                        if snap is not None and args.get("x_norm") is not None and args.get("y_norm") is not None:
                            x_px, y_px = snap.norm_to_screen_xy(int(args["x_norm"]), int(args["y_norm"]))
                        ok_ms, msg_ms = await asyncio.to_thread(
                            self.bridge.execute_modifier_scroll,
                            int(args.get("delta", -240) or -240),
                            [str(m) for m in (args.get("modifiers") or [])],
                            x_px,
                            y_px,
                            snap,
                        )
                        result = {"status": "EXECUTED" if ok_ms else "ERROR", "note": msg_ms}
                    elif name == "switch_monitor":
                        idx_m = int(args.get("monitor_index", 0) or 0)
                        if idx_m <= 0:
                            result = {"status": "OK", "monitors": self.bridge.list_monitors(), "active_monitor": self.bridge.monitor_index}
                        else:
                            ok_m, msg_m = self.bridge.switch_monitor(idx_m)
                            result = {"status": "EXECUTED" if ok_m else "ERROR", "message": msg_m, "monitors": self.bridge.list_monitors()}
                    elif name == "remember_user_rule":
                        rule_txt = str(args.get("rule", "") or "").strip()
                        sc_txt = str(args.get("scope", "global") or "global").strip()
                        rid, is_new = self.episodic_memory.remember_rule(rule_txt, scope=sc_txt)
                        result = {
                            "status": "SAVED" if rid else "ERROR",
                            "rule_id": rid,
                            "is_new": is_new,
                            "scope": sc_txt,
                            "rule": rule_txt,
                        }
                    elif name == "recall_memory":
                        q_txt = str(args.get("query", "") or "")
                        sc_txt = str(args.get("scope", "") or "")
                        if not sc_txt and self.latest_snapshot is not None:
                            sc_txt = normalize_app_key(self.latest_snapshot.window_title)
                        items = self.episodic_memory.recall(query=q_txt, app_key=sc_txt, limit=10)
                        result = {"status": "OK", "items": items, "count": len(items)}
                    elif name == "list_mcp_tools":
                        res_mcp = await asyncio.to_thread(self.mcp_hub.list_all_tools)
                        result = {"status": "OK", **res_mcp}
                    elif name == "call_mcp_tool":
                        import json as _json
                        srv = str(args.get("server", "") or "").strip()
                        tname = str(args.get("tool_name", "") or "").strip()
                        raw_a = str(args.get("arguments_json", "{}") or "{}").strip()
                        try:
                            a_dict = _json.loads(raw_a) if raw_a else {}
                            if not isinstance(a_dict, dict):
                                a_dict = {}
                        except Exception:
                            a_dict = {}
                        ok_mc, out_mc = await asyncio.to_thread(self.mcp_hub.call_tool, srv, tname, a_dict)
                        result = {"status": "EXECUTED" if ok_mc else "ERROR", "server": srv, "tool": tname, "output": out_mc}
                    elif name == "delegate_task":
                        self._raw_gui_streak = 0
                        d_goal = str(args.get("goal", "") or self.last_user_utterance)
                        # Asked while another task ran, in words that task was given: it has done this part already.
                        if t_called < self._driver_ended_at and any(
                            t <= self._driver_ended_at and similarity(w, d_goal) >= 0.6 and same_exact_parts(w, d_goal) for t, w in self._passed_on
                        ):
                            result = {"status": "ALREADY_HANDLED", "message": "The task that was running was given these words and took them "
                                                                              "into account; its own result says how it ended."}
                        else:
                            result = await self._run_delegated_task(
                                session=session, goal=d_goal, max_turns=int(args.get("max_turns", 8) or 8),
                            )
                    elif name == "annotate_screen":
                        if self.screen_hud is not None:
                            self.screen_hud.show_annotation(
                                shape=str(args.get("shape", "circle")),
                                x_norm=int(args.get("x_norm", 500)),
                                y_norm=int(args.get("y_norm", 500)),
                                label=str(args.get("label", "")),
                                color=str(args.get("color", "#22C55E")),
                                duration_sec=float(args.get("duration_sec", 8.0)),
                            )
                            result = {"status": "EXECUTED", "message": f"Drew on-screen {args.get('shape')} annotation."}
                        else:
                            result = {"status": "ERROR", "message": "Screen HUD is disabled."}
                    elif name == "clear_annotations":
                        if self.screen_hud is not None:
                            self.screen_hud.clear_annotations()
                        result = {"status": "EXECUTED", "message": "Cleared screen annotations."}
                    elif name == "system2_inspect_screen":
                        snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                        self.latest_snapshot = snap
                        if self.system2 is None:
                            result = {"status": "ERROR", "message": "System 2 is disabled."}
                        else:
                            q = str(args.get("question", "Verify current screen state and target coordinates."))
                            self._ui_state("acting", "System 2 inspecting screen...")
                            ver = await self.system2.inspect_and_verify_screen(
                                jpeg_bytes=_grounding_jpeg(snap),
                                question=q,
                                goal=self.goal or self.last_user_utterance,
                                window_title=snap.window_title,
                            )
                            result = {"status": "OK", **(ver or {"observation": "No response from System 2"})}
                    elif name == "create_plan":
                        import json as _json

                        p_goal = str(args.get("goal", "") or self.last_user_utterance or "Task")
                        raw_s = str(args.get("steps_json", "[]") or "[]")
                        try:
                            parsed_steps = _json.loads(raw_s)
                            if not isinstance(parsed_steps, list):
                                parsed_steps = [str(parsed_steps)]
                        except Exception:
                            parsed_steps = [s.strip() for s in raw_s.splitlines() if s.strip()]
                        plan = self.plan_manager.create_plan(p_goal, parsed_steps)
                        if not self.goal_active:
                            self._begin_goal(plan.goal)
                        self._ui_plan()
                        snap = self.latest_snapshot
                        result = {
                            "status": "PLAN_CREATED",
                            "plan_id": plan.plan_id,
                            "total_steps": len(plan.steps),
                            "plan_status": self.plan_manager.format_compact_banner(snap),
                            "verification": self.plan_manager.verify_step_against_snapshot(snap),
                        }
                    elif name == "update_plan":
                        import json as _json

                        op = str(args.get("operation", "") or "")
                        sid = int(args["step_id"]) if args.get("step_id") is not None else None
                        ntitle = str(args.get("new_title", "") or "")
                        raw_s = str(args.get("steps_json", "") or "").strip()
                        parsed_steps = None
                        if raw_s:
                            try:
                                parsed_steps = _json.loads(raw_s)
                            except Exception:
                                parsed_steps = None
                        ok, msg = self.plan_manager.update_plan(op, step_id=sid, new_title=ntitle, raw_steps=parsed_steps)
                        self._ui_plan()
                        result = {
                            "status": "OK" if ok else "ERROR",
                            "message": msg,
                            "plan_status": self.plan_manager.format_compact_banner(self.latest_snapshot),
                        }
                    elif name == "cancel_plan":
                        msg = self.plan_manager.cancel_plan(str(args.get("reason", "Cancelled")))
                        self.goal_active = False
                        self._cancel_watchdog()
                        if self.overlay is not None:
                            self.overlay.set_plan_status("Plan cancelled")
                        result = {"status": "PLAN_CANCELLED", "message": msg}
                    elif name == "get_plan_status":
                        snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                        self.latest_snapshot = snap
                        result = {
                            "status": "OK",
                            "verification": self.plan_manager.verify_step_against_snapshot(snap),
                            "plan_status": self.plan_manager.format_compact_banner(snap),
                            "elements": snap.compact_element_table(),
                        }
                    elif name == "queue_actions":
                        parsed_a = _parse_steps_list(args.get("actions_json"))
                        added = self.plan_manager.enqueue_actions(parsed_a)
                        if not self.goal_active and added > 0:
                            self._begin_goal(self.last_user_utterance or "Queued action sequence")
                        batch_results = []
                        while self.plan_manager.queue:
                            if time.monotonic() < self._cancel_cooldown_until or self.stop_event.is_set():
                                self.plan_manager.queue.clear()
                                batch_results.append({"status": "CANCELLED_BY_USER"})
                                break
                            if self.plan_manager.plan and self.plan_manager.plan.paused:
                                batch_results.append({"status": "PAUSED"})
                                break
                            qitem = self.plan_manager.queue.popleft()
                            snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                            self.latest_snapshot = snap
                            if qitem.tool_name in {"browser_click_dom", "browser_type_dom", "browser_navigate"}:
                                dom_client = getattr(self.bridge, "browser_dom", None)
                                if dom_client is None:
                                    batch_results.append({"tool": qitem.tool_name, "status": "ERROR", "message": "CDP disabled"})
                                    break
                                if qitem.tool_name == "browser_click_dom":
                                    ok, msg = await asyncio.to_thread(dom_client.click_dom_element, int(qitem.args["dom_id"]), snap.window_title, bool(qitem.args.get("double_click", False)))
                                elif qitem.tool_name == "browser_type_dom":
                                    ok, msg = await asyncio.to_thread(dom_client.type_dom_element, int(qitem.args["dom_id"]), str(qitem.args.get("text", "")), bool(qitem.args.get("clear_first", True)), bool(qitem.args.get("press_enter", False)), snap.window_title)
                                else:
                                    ok, msg = await asyncio.to_thread(dom_client.navigate, str(qitem.args.get("url", "")), snap.window_title)
                                batch_results.append({"tool": qitem.tool_name, "status": "EXECUTED" if ok else "ERROR", "message": msg})
                                if not ok:
                                    self.plan_manager.queue.clear()
                                    break
                                await asyncio.sleep(0.25)
                            else:
                                obs = self._tool_to_observation(qitem.tool_name, qitem.args)
                                step_res = await self._run_decisions_and_execute(session, obs)
                                batch_results.append({"tool": qitem.tool_name, "status": step_res.get("status"), "message": step_res.get("message", "")})
                                if step_res.get("status") not in {"EXECUTED", "DONE"}:
                                    self.plan_manager.queue.clear()
                                    break
                        post_snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                        self.latest_snapshot = post_snap
                        await session.send_realtime_input(
                            video=types.Blob(data=post_snap.som_jpeg_bytes, mime_type="image/jpeg")
                        )
                        self._ui_plan()
                        result = {
                            "status": "QUEUE_FINISHED",
                            "executed_count": len(batch_results),
                            "results": batch_results,
                            "plan_status": self.plan_manager.format_compact_banner(post_snap),
                            "elements": post_snap.compact_element_table(),
                        }
                    elif name == "list_recorded_workflows":
                        wfs = self.workflow_library.list_workflows()
                        result = {
                            "status": "OK",
                            "count": len(wfs),
                            "workflows": [
                                {
                                    "id": wf.id,
                                    "name": wf.name,
                                    "summary": wf.summary,
                                    "parameters": [p.model_dump() for p in wf.parameters],
                                    "steps_count": len(wf.steps),
                                }
                                for wf in wfs
                            ],
                        }
                    elif name == "run_recorded_workflow":
                        import json as _json

                        wf_ref = str(args.get("workflow_name", "latest") or "latest")
                        extra = str(args.get("extra_instruction", "") or "")
                        overrides_raw = str(args.get("overrides_json", "") or "").strip()
                        overrides_dict: Dict[str, Any] = {}
                        if overrides_raw:
                            try:
                                parsed = _json.loads(overrides_raw)
                                if isinstance(parsed, dict):
                                    overrides_dict = parsed
                            except Exception:
                                pass
                        wf = self.workflow_library.find(wf_ref)
                        if wf is None:
                            result = {
                                "status": "NOT_FOUND",
                                "message": f"No recorded workflow matching '{wf_ref}'. Ask the user to click ● REC (or press F9) first.",
                            }
                        else:
                            plan_prompt = self.workflow_library.build_execution_prompt(
                                workflow=wf,
                                overrides=overrides_dict,
                                extra_instruction=extra,
                            )
                            self._begin_goal(f"Automate workflow: {wf.name}")
                            self._ui_state("acting", f"Automating: {wf.name}")
                            snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                            self.latest_snapshot = snap
                            await session.send_realtime_input(
                                video=types.Blob(data=snap.som_jpeg_bytes, mime_type="image/jpeg")
                            )
                            result = {
                                "status": "READY_TO_EXECUTE",
                                "workflow_id": wf.id,
                                "workflow_name": wf.name,
                                "execution_plan": plan_prompt,
                                "active_window": snap.window_title,
                                "elements": snap.compact_element_table(),
                                "next_instruction": "Begin executing step 1 of execution_plan immediately using your Windows tools.",
                            }
                    else:
                        # Hard safety gate: NEVER close windows or browser tabs unless the user explicitly asked to close/quit!
                        _close_intent_rx = re.compile(r"\b(close|quit|exit|ferme|fermer|kill|shut\s*down|terminer)\b", re.IGNORECASE)
                        _user_intent_txt = f"{self.goal or ''} {self.last_user_utterance or ''}"
                        _hk_raw = [str(k).strip().lower() for k in (args.get("keys") or [])] if name == "press_hotkey" else []
                        _is_close_hk = set(_hk_raw) in ({"alt", "f4"}, {"ctrl", "w"}, {"ctrl", "shift", "w"}, {"ctrl", "q"})
                        if (name == "close_window" or _is_close_hk) and not _close_intent_rx.search(_user_intent_txt):
                            self._goal_had_friction = True
                            result = {
                                "status": "BLOCKED_SAFETY",
                                "ok": False,
                                "message": (
                                    f"REFUSED destructive close action ({name} {_hk_raw or args.get('window_title', '')}): "
                                    "the user did NOT ask to close any app, window, or browser tab! "
                                    "To dismiss a popup or overlay inside a site, press Escape or click inside the webpage instead."
                                ),
                            }
                        # Action-triggered persistence: activate goal tracking only when an actual PC action runs
                        elif name == "mark_done":
                            if self._goal_had_friction:
                                result = {
                                    "status": "REJECTED",
                                    "ok": False,
                                    "message": (
                                        "Refusing mark_done: a recent action failed, was blocked, or had NO_EFFECT. "
                                        "The task is NOT verified complete. Do NOT tell the user it succeeded — fix the issue or report honestly what failed."
                                    ),
                                }
                            elif self._mark_done_rejections >= 2:
                                self.goal_active = False
                                self._ui_state(self._standby_state(), "Incomplete")
                                result = {
                                    "status": "INCOMPLETE_STOP",
                                    "ok": False,
                                    "message": (
                                        "STOP CLAIMING SUCCESS: visual verification already rejected mark_done twice. "
                                        "The task is NOT complete. Tell the user honestly what did not work and ask how they want to proceed."
                                    ),
                                }
                            else:
                                verified_ok = True
                                verify_note = ""
                                if (
                                    getattr(self.config, "verify_mark_done", True)
                                    and self.latest_snapshot is not None
                                    and self.latest_snapshot.som_jpeg_bytes
                                    and getattr(self.config, "api_key", "")
                                ):
                                    try:
                                        v_ok, v_prob, v_ev, v_ms = await asyncio.to_thread(
                                            self.decision2.verify_mark_done,
                                            self.latest_snapshot.som_jpeg_bytes,
                                            self.goal or self.last_user_utterance,
                                            str(args.get("summary", "")),
                                            self._goal_attempts,
                                        )
                                        verify_note = f"Decision2 verify: P(done)={v_prob:.2f}, ev={v_ev:.1f} ({v_ms:.0f}ms)"
                                        logger.info(verify_note)
                                        if not v_ok:
                                            verified_ok = False
                                            self._mark_done_rejections += 1
                                    except Exception as exc:
                                        logger.debug("Decision2 mark_done verify skipped: %s", exc)
                                if not verified_ok:
                                    result = {
                                        "status": "MARK_DONE_REJECTED",
                                        "ok": False,
                                        "message": (
                                            f"Visual verifier rejected premature mark_done ({verify_note}). "
                                            "DO NOT claim success! Inspect the live screen and fix what is missing, or tell the user honestly it is unfinished."
                                        ),
                                        "elements": self.latest_snapshot.compact_element_table() if self.latest_snapshot else "",
                                    }
                                else:
                                    obs = self._tool_to_observation(name, args)
                                    result = await self._run_decisions_and_execute(session, obs)
                        elif name != "mark_done" and not self.goal_active:
                            self._begin_goal(self.last_user_utterance or f"{name}({args})")
                            obs = self._tool_to_observation(name, args)
                            result = await self._run_decisions_and_execute(session, obs)
                        else:
                            obs = self._tool_to_observation(name, args)
                            result = await self._run_decisions_and_execute(session, obs)
                except Exception as exc:
                    logger.exception("Unhandled error while executing tool %s", name)
                    result = {"status": "ERROR", "message": f"Tool execution error: {exc}"}
                if isinstance(result, dict):
                    if name in {"click_ui", "move_mouse", "drag_mouse"}:
                        self._raw_gui_streak = getattr(self, "_raw_gui_streak", 0) + 1
                        if self._raw_gui_streak >= 3:
                            result.setdefault(
                                "DELEGATION_RULE",
                                "STOP raw clicking/moving step-by-step (3+ raw GUI calls in a row). "
                                "Call delegate_task(goal=...) immediately so Decision2Driver + Specialist Grounder handles this multi-step task accurately!",
                            )
                    elif name in {"delegate_task", "start_autonomous_mode", "mark_done"}:
                        self._raw_gui_streak = 0
                    st_up = str(result.get("status", "")).upper()
                    if (
                        st_up in {
                            "NO_EFFECT", "STUCK_NO_EFFECT", "ERROR", "BLOCKED", "BLOCKED_SAFETY",
                            "MODAL_BLOCKED", "REJECTED", "MARK_DONE_REJECTED", "INCOMPLETE",
                            "INCOMPLETE_STOP", "NOT_FOUND_SKIPPED", "DUPLICATE_SKIPPED",
                            "REJECTED_SELF_APPROVAL",
                        }
                        or result.get("ok") is False
                    ):
                        result.setdefault(
                            "HONESTY_RULE",
                            "STOP BEING OPTIMISTIC: this action FAILED or produced NO verified effect. "
                            "DO NOT say 'Done', 'Completed', 'Success', or narrate it as finished. "
                            "State plainly what failed based on the tool message and retry or ask the user.",
                        )

                responses.append(types.FunctionResponse(id=fc.id, name=name, response=result))
                st_out = str(result.get("status", ""))
                logger.info("Tool response ready: %s -> status=%s", name, st_out)

                if not turn_fence_reason and name in _mutating_tools:
                    cur_snap = self.latest_snapshot
                    cur_win = cur_snap.window_title if cur_snap else ""
                    cur_modal = getattr(cur_snap, "modal_dialog_title", "") if cur_snap else ""
                    if cur_modal != turn_start_modal:
                        turn_fence_reason = (
                            f"a modal dialog opened ('{cur_modal}')"
                            if cur_modal
                            else "the modal dialog closed"
                        )
                    elif turn_start_win and cur_win and cur_win != turn_start_win:
                        turn_fence_reason = f"active window changed from '{turn_start_win}' to '{cur_win}'"
                    elif st_out in {"STUCK_NO_EFFECT", "NEEDS_USER_CONFIRMATION", "BLOCKED", "NO_EFFECT", "MODAL_BLOCKED"}:
                        turn_fence_reason = f"previous call '{name}' returned {st_out}"
                elif not turn_fence_reason and name == "mark_done" and st_out == "REJECTED":
                    turn_fence_reason = "mark_done was REJECTED — goal is not visually complete yet"

            await self._send_tool_results(session, responses)

    async def _send_tool_results(self, session: Any, responses: List[types.FunctionResponse]) -> None:
        """Hand the results to the voice model, also when its connection was renewed while a long task ran."""
        if self._active_session in (None, session):
            try:
                await session.send_tool_response(function_responses=responses)
                logger.info("Sent %d tool response(s) to Gemini 4 Live.", len(responses))
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("The voice connection closed before the result was sent (%s); telling the next one.", type(exc).__name__)
        summary = "; ".join(f"{r.name}: {str(r.response)[:700]}" for r in responses)
        for _ in range(120):
            if self._active_session not in (None, session):
                await self._tell_model(f"The task you started before the connection was renewed has ended. Result: {summary}\n"
                                       "Tell the user the outcome in one short sentence. Do not start it again.")
                return
            if self.stop_event.is_set():
                return
            await asyncio.sleep(0.5)

    async def _tell_model(self, text: str) -> None:
        """A note from the program (not the user) to the voice model."""
        if self._active_session is None:
            return
        try:
            await self._active_session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=f"[SYSTEM NOTE] {text}")]), turn_complete=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Note to the voice model not sent: %s", exc)

    async def _run_decisions_and_execute(self, session: Any, obs: LiveObservation) -> Dict[str, Any]:
        t_obs0 = time.monotonic()
        snapshot = self.latest_snapshot
        max_age = float(getattr(self.config, "snapshot_reuse_max_age_sec", 0.35))
        if snapshot is None or (time.time() - float(getattr(snapshot, "timestamp", 0.0))) > max_age:
            snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
            self.latest_snapshot = snapshot
            obs_ms = (time.monotonic() - t_obs0) * 1000.0
        else:
            obs_ms = 0.0
            if hasattr(self.bridge, "adopt_snapshot"):
                await asyncio.to_thread(self.bridge.adopt_snapshot, snapshot)

        t_dec0 = time.monotonic()
        decision = self.decisions_model.decide(
            goal=self.goal,
            snapshot=snapshot,
            observation=obs,
            history=self.history,
        )
        dec_ms = (time.monotonic() - t_dec0) * 1000.0
        logger.info(
            "DecisionsModel -> action=%s target=%s xy=(%s,%s) safety=%s score=%.2f reason=%s",
            decision.action.value,
            decision.target_element_id,
            decision.x_norm,
            decision.y_norm,
            decision.safety_tier.value,
            decision.score,
            decision.reason,
        )

        record = StepRecord(
            step_index=len(self.history) + 1,
            timestamp=time.time(),
            dom_hash=snapshot.dom_hash,
            window_title=snapshot.window_title,
            observation=obs,
            decision=decision,
        )

        if decision.action == ActionType.WAIT and not snapshot.elements and obs.target_description:
            # Recover automatically if the cached snapshot had skipped UIA (e.g. after a fast game/canvas action)
            fresh_snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot, False)
            if fresh_snap.elements:
                snapshot = fresh_snap
                self.latest_snapshot = fresh_snap
                decision = self.decisions_model.decide(
                    goal=self.goal,
                    snapshot=snapshot,
                    observation=obs,
                    history=self.history,
                )
                record.dom_hash = snapshot.dom_hash
                record.window_title = snapshot.window_title
                record.decision = decision

        if decision.action == ActionType.WAIT:
            return {
                "status": "NOT_FOUND_SKIPPED",
                "message": decision.reason,
                "active_window": snapshot.window_title,
                "plan_status": self.plan_manager.format_compact_banner(snapshot),
                "elements": snapshot.compact_element_table(),
                "next_instruction": "That button is not on screen right now. Check the updated elements list and move to the next step instead of retrying.",
            }

        dup_reason = self.deduplicator.check_duplicate(
            action=decision.action.value,
            target_label=decision.target_label or decision.app_or_url or "",
            dom_hash=snapshot.dom_hash,
            extra=str(decision.text or decision.hotkey or ""),
            x_norm=decision.x_norm,
            y_norm=decision.y_norm,
        )
        if dup_reason:
            logger.info("Deduplicator: %s", dup_reason)
            return {
                "status": "DUPLICATE_SKIPPED",
                "message": dup_reason,
                "active_window": snapshot.window_title,
                "plan_status": self.plan_manager.format_compact_banner(snapshot),
                "elements": snapshot.compact_element_table(),
                "next_instruction": "This exact action was just executed on this screen. Do not repeat it; move to the next step.",
            }

        modal_title = getattr(snapshot, "modal_dialog_title", "")
        if modal_title:
            # Hard code gate: never allow drawing/drags/background clicks/app hotkeys behind an open modal dialog!
            lbl_low = (decision.target_label or obs.target_description or "").strip().lower()
            modal_allow_words = (
                "ne pas enregistrer", "don't save", "dont save", "discard", "enregistrer", "save",
                "annuler", "cancel", "oui", "yes", "non", "no", "ok", "remplacer", "replace",
                "nom du fichier", "file name", "fermer", "close", "retry", "réessayer", "ignorer", "ignore",
            )
            allowed_on_modal = False
            if decision.action in {ActionType.DONE, ActionType.ABORT, ActionType.ASK_USER}:
                allowed_on_modal = True
            elif decision.action == ActionType.TYPE:
                allowed_on_modal = True
            elif decision.action == ActionType.HOTKEY:
                hk_set = {str(k).strip().lower() for k in (decision.hotkey or [])}
                allowed_on_modal = bool(hk_set) and hk_set <= {"enter", "return", "esc", "escape", "tab", "shift", "left", "right", "up", "down", "space"}
            elif decision.action in {ActionType.CLICK, ActionType.DOUBLE_CLICK}:
                if any(w in lbl_low for w in modal_allow_words):
                    allowed_on_modal = True
                elif decision.target_element_id is not None:
                    el_m = snapshot.get_element(decision.target_element_id)
                    if el_m is not None and (
                        el_m.control_type in {"Edit", "ComboBox"}
                        or any(w in (el_m.name or "").lower() for w in modal_allow_words)
                    ):
                        allowed_on_modal = True
            if not allowed_on_modal:
                modal_btns = [
                    f"[{el.id}] {el.control_type}: {el.short_label()}"
                    for el in snapshot.elements
                    if el.control_type in {"Button", "Edit", "ComboBox"}
                    and (
                        el.control_type == "Edit"
                        or any(w in (el.name or "").lower() for w in modal_allow_words)
                    )
                ][:10]
                return {
                    "status": "MODAL_BLOCKED",
                    "modal_dialog": modal_title,
                    "message": (
                        f"Blocked '{decision.action.value}' ({decision.target_label or ''}) because modal dialog "
                        f"'{modal_title}' is open. Handle the dialog FIRST using one of its buttons/fields."
                    ),
                    "dialog_controls": modal_btns,
                    "elements": snapshot.compact_element_table(),
                }

        if decision.action == ActionType.DONE:
            # --- Hard visual-verification gate: never claim done on the model's word alone. ---
            # Capture a fresh frame and ask System 2 to verify the goal is actually achieved on screen.
            verify_snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
            self.latest_snapshot = verify_snap
            await session.send_realtime_input(
                video=types.Blob(data=verify_snap.som_jpeg_bytes, mime_type="image/jpeg")
            )

            verified = False
            verify_obs = ""
            if self.system2 is not None:
                try:
                    vr = await asyncio.wait_for(
                        self.system2.inspect_and_verify_screen(
                            jpeg_bytes=_grounding_jpeg(verify_snap),
                            question=(
                                f"Has the goal been fully accomplished? "
                                f"Goal: {self.goal or self.last_user_utterance}\n"
                                f"Look at the current screenshot and answer verified=true ONLY if the task result "
                                f"is visibly present and complete. If anything is still missing, incomplete, "
                                f"or just attempted-but-not-done, answer verified=false and say exactly what remains."
                            ),
                            goal=self.goal or self.last_user_utterance,
                            window_title=verify_snap.window_title,
                        ),
                        timeout=6.0,
                    )
                    if vr:
                        verified = bool(vr.get("verified", False))
                        verify_obs = str(vr.get("observation", ""))[:200]
                except asyncio.TimeoutError:
                    logger.debug("System2 mark_done verification timed out.")
                except Exception as exc:
                    logger.debug("System2 mark_done verification failed: %s", exc)

            if not verified:
                # Fallback: if System 2 is unavailable/exhausted, at least require that the
                # last action actually changed the screen before allowing completion.
                if not self._last_action_changed_screen:
                    self._goal_had_friction = True
                    return {
                        "status": "REJECTED",
                        "message": (
                            f"Refusing mark_done: goal not visually verified. System 2 check: "
                            f"{verify_obs or 'unavailable'}. The task result is not visibly present on screen. "
                            f"Keep acting until the result is actually visible, or ask the user."
                        ),
                        "active_window": verify_snap.window_title,
                        "elements": verify_snap.compact_element_table(),
                        "next_instruction": "The goal is not yet complete visually. Continue acting or ask the user.",
                    }

            self.goal_active = False
            self._goal_epoch += 1
            self._spawn_reflection(outcome="DONE")
            self._ui_state("listening", "Done — ready for next task")
            self.history.append(record)
            self._log_step(record, verify_snap.dom_hash)
            logger.info("Goal complete! Ready for next goal or type 'stop'.")
            return {"status": "DONE", "reason": decision.reason}

        if decision.action == ActionType.ABORT or decision.safety_tier == SafetyTier.BLOCK:
            self.goal_active = False
            self._goal_epoch += 1
            self._cancel_watchdog()
            self.history.append(record)
            self._log_step(record, snapshot.dom_hash)
            return {
                "status": "BLOCKED",
                "reason": decision.reason,
                "instruction": "Inform the user why this action was blocked.",
            }

        if decision.action == ActionType.ASK_USER:
            # He is unsure or stuck. There is nothing to say yes to, so no question with buttons: he looks again.
            self.history.append(record)
            return {
                "status": "NOT_DONE",
                "reason": decision.reason,
                "elements": snapshot.compact_element_table(),
                "instruction": "Nothing was done. Look at the screen again and try another way (another control, keys, scrolling). "
                               "Ask the user only when you can't go on without something only they know.",
            }

        if self._needs_yes(decision, snapshot):
            self._ui_state("confirm", f"{decision.action.value.replace('_', ' ').capitalize()}: {decision.target_label or decision.window_title_query or ''}".rstrip(": "))
            self.pending_decision = decision
            self.pending_snapshot = snapshot
            self._pending_decision_ts = time.monotonic()
            self._cancel_watchdog()
            self.history.append(record)
            return {
                "status": "NEEDS_USER_CONFIRMATION",
                "proposed_action": decision.action.value,
                "target": decision.target_label,
                "reason": decision.reason,
                "instruction": "Ask the user to confirm or cancel, then call confirm_pending_action.",
            }

        self._ui_state("acting", f"{decision.action.value}: {decision.target_label or decision.window_title_query or decision.app_or_url or ''}")
        surface = _snapshot_surface(snapshot)
        ground_jpeg = _grounding_jpeg(snapshot)
        # Multimodal System 2 Pre-Aim using CLEAN unannotated image + adaptive Stage-2 zoomed crop
        inf_ms = 0.0
        s2_calls_used = 0
        if (
            self.system2 is not None
            and self.config.system2_pre_aim_spatial
            and should_pre_aim_spatial(decision, snapshot)
            and not obs.screen_summary.startswith("System2 precision")
        ):
            s2_calls_used += 1
            t_inf0 = time.monotonic()
            pre_aim = None
            if getattr(self.config, "best_of_n_grounding", True) and hasattr(self, "visual_grounder"):
                pre_aim = await asyncio.to_thread(
                    self.visual_grounder.locate_verified_target,
                    ground_jpeg,
                    decision.target_label,
                    self.goal or self.last_user_utterance,
                    snapshot.window_title,
                    (decision.x_norm, decision.y_norm),
                )
            if pre_aim is None:
                pre_aim = await self.system2.locate_exact_target(
                    jpeg_bytes=ground_jpeg,
                    target_label=decision.target_label,
                    goal=self.goal or self.last_user_utterance,
                    window_title=snapshot.window_title,
                    prev_xy=(decision.x_norm, decision.y_norm),
                )
            if pre_aim is not None:
                px_n, py_n, _ = pre_aim
                decision.x_norm = px_n
                decision.y_norm = py_n
                # Stage 2: refine on native-resolution adaptive zoomed crop around Stage-1 target
                try:
                    crop_jpeg, crop_box = await asyncio.to_thread(
                        self.bridge.capture_region_zoom_jpeg,
                        px_n,
                        py_n,
                        surface.stage2_crop_px,
                        surface.stage2_out_px,
                    )
                    if crop_jpeg:
                        refined = await self.system2.refine_target_on_crop(
                            crop_jpeg_bytes=crop_jpeg,
                            crop_box=crop_box,
                            screen_w=snapshot.width,
                            screen_h=snapshot.height,
                            target_label=decision.target_label,
                            goal=self.goal or self.last_user_utterance,
                            window_title=snapshot.window_title,
                        )
                        if refined is not None:
                            rx_n, ry_n, _ = refined
                            if abs(rx_n - px_n) <= 180 and abs(ry_n - py_n) <= 180:
                                decision.x_norm, decision.y_norm = rx_n, ry_n
                except Exception as exc:
                    logger.debug("Stage-2 crop refinement skipped: %s", exc)
            inf_ms = (time.monotonic() - t_inf0) * 1000.0

        # Bind input to the exact observed window instance (hwnd + pid + start time)
        # so retyping/clicking never lands on a different window sharing a title.
        identity = getattr(self.bridge, "_last_real_window_identity", None)
        if identity:
            decision.input_target_hwnd = identity[0]
            decision.input_target_pid = identity[1]
            decision.input_target_start_time = identity[2]

        t_exec0 = time.monotonic()
        # Unified Browser DOM auto-routing with proximity disambiguation for duplicate labels
        routed_dom = False
        ok = False
        exec_note = ""
        dom_client = getattr(self.bridge, "browser_dom", None)
        if (
            dom_client is not None
            and decision.action == ActionType.CLICK
            and getattr(snapshot, "dom_elements", None)
            and decision.target_label
        ):
            de = _pick_best_dom_element(snapshot, decision.target_label, decision.x_norm, decision.y_norm)
            if de is not None:
                ok, exec_note = await asyncio.to_thread(
                    dom_client.click_dom_element, de.dom_id, snapshot.window_title, False
                )
                if ok:
                    routed_dom = True
                    exec_note = f"[DOM #{de.dom_id}] {exec_note}"
        if not routed_dom:
            ok, exec_note = await asyncio.to_thread(self.bridge.execute, decision, snapshot)
        exec_ms = (time.monotonic() - t_exec0) * 1000.0
        if ok:
            self.deduplicator.record(
                action=decision.action.value,
                target_label=decision.target_label or decision.app_or_url or '',
                dom_hash=snapshot.dom_hash,
                extra=str(decision.text or decision.hotkey or ''),
                x_norm=decision.x_norm,
                y_norm=decision.y_norm,
            )
        record.executed = ok
        record.execution_note = exec_note
        self.history.append(record)
        self.goal_step_count += 1

        if self.config.dry_run:
            self._log_step(record, snapshot.dom_hash)
            self.goal_active = False
            return {"status": "DRY_RUN_SIMULATED", "note": exec_note}

        is_win_op = decision.action in {
            ActionType.LAUNCH_APP,
            ActionType.FOCUS_WINDOW,
            ActionType.CLOSE_WINDOW,
            ActionType.MINIMIZE_WINDOW,
            ActionType.MAXIMIZE_WINDOW,
        }
        settle_timeout = 0.85 if is_win_op else surface.settle_timeout_sec
        t_settle0 = time.monotonic()
        if getattr(self.config, "adaptive_settle", True) and hasattr(self.bridge, "wait_for_change"):
            _, settle_ms = await asyncio.to_thread(
                self.bridge.wait_for_change,
                settle_timeout,
                0.045,
                0.35 if is_win_op else 0.055,  # an app that starts first only flashes in the taskbar
            )
        else:
            await asyncio.sleep(0.55 if is_win_op else 0.25)
            settle_ms = (time.monotonic() - t_settle0) * 1000.0

        # Only skip UIA extraction on realtime 3D/board games during pure key/scroll bursts.
        # NEVER drop UIA toolbars/dialogs after DRAG or HOTKEY (e.g. Paint ribbon, Ctrl+S Save dialog)!
        skip_uia_post = (
            (surface.is_realtime_3d or surface.is_board_game)
            and decision.action in {ActionType.HOTKEY, ActionType.SCROLL}
            and not (decision.hotkey and any(k.lower() in {"ctrl", "alt", "win"} for k in decision.hotkey))
        )
        next_snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot, skip_uia_post)
        if skip_uia_post and not next_snapshot.elements and next_snapshot.window_title == snapshot.window_title:
            next_snapshot.elements = list(snapshot.elements)
        self.latest_snapshot = next_snapshot
        self._last_sent_cursor_px = next_snapshot.cursor_px
        await session.send_realtime_input(
            video=types.Blob(data=next_snapshot.som_jpeg_bytes, mime_type="image/jpeg")
        )
        self._log_step(record, next_snapshot.dom_hash)

        state_changed = snapshots_differ(snapshot, next_snapshot)
        # Fast 0ms UIA selection/toggle check: clicking an already-selected Paint tool/color/tab/checkbox is idempotent!
        clicked_el = snapshot.get_element(decision.target_element_id) if decision.action == ActionType.CLICK else None
        is_uia_already_selected = bool(
            ok
            and not state_changed
            and clicked_el is not None
            and clicked_el.is_selected is True
        )
        if is_uia_already_selected:
            state_changed = True
        self._last_action_changed_screen = bool(state_changed)
        if not ok or not state_changed:
            self._goal_had_friction = True
            self._consecutive_no_effect += 1
        else:
            self._consecutive_no_effect = 0

        # Hard stop: if the same action keeps producing zero screen change,
        # don't let the model blindly repeat it forever. Force a re-think and reset
        # the counter so a fresh recovery approach isn't permanently locked out.
        if self._consecutive_no_effect >= 3:
            stuck_count = self._consecutive_no_effect
            self._consecutive_no_effect = 0
            self.goal_active = False
            self._goal_epoch += 1
            return {
                "status": "STUCK_NO_EFFECT",
                "reason": (
                    f"Stopped after {stuck_count} consecutive actions with zero visible screen change. "
                    f"Last attempt: {exec_note}. Do not mark_done — ask the user or try a completely different approach."
                ),
            }

        # On-demand System 2 precision retry with strict timeout + per-step budget + epoch/window staleness guard
        # Skip wasteful retries on blind generic surfaces (e.g. "Canvas", "Map", "Board") or when a modal blocks it.
        modal_active = bool(getattr(next_snapshot, "modal_dialog_title", ""))
        if (
            self.system2 is not None
            and s2_calls_used == 0
            and not modal_active
            and isinstance(self.decisions_model, HybridDecisionsModel)
            and should_pre_aim_spatial(decision, next_snapshot)
            and self.decisions_model.should_escalate_precision_aim(
                decision=decision,
                ok=ok,
                state_changed=state_changed,
                already_retried=False,
            )
        ):
            s2_calls_used += 1
            epoch_at_start = self._goal_epoch
            window_at_start = next_snapshot.window_title
            self._ui_state("acting", f"System2 aim: {decision.target_label[:34]}")
            retry_surface = _snapshot_surface(next_snapshot)
            located = await self.system2.locate_exact_target(
                jpeg_bytes=_grounding_jpeg(next_snapshot),
                target_label=decision.target_label,
                goal=self.goal,
                window_title=next_snapshot.window_title,
                prev_xy=(decision.x_norm, decision.y_norm),
            )
            if located is not None:
                rx0, ry0, r0_reason = located
                try:
                    crop_jpeg, crop_box = await asyncio.to_thread(
                        self.bridge.capture_region_zoom_jpeg,
                        rx0,
                        ry0,
                        retry_surface.stage2_crop_px,
                        retry_surface.stage2_out_px,
                    )
                    if crop_jpeg:
                        refined_retry = await self.system2.refine_target_on_crop(
                            crop_jpeg_bytes=crop_jpeg,
                            crop_box=crop_box,
                            screen_w=next_snapshot.width,
                            screen_h=next_snapshot.height,
                            target_label=decision.target_label,
                            goal=self.goal,
                            window_title=next_snapshot.window_title,
                        )
                        if refined_retry is not None:
                            rrx, rry, rr_reason = refined_retry
                            if abs(rrx - rx0) <= 180 and abs(rry - ry0) <= 180:
                                located = (rrx, rry, rr_reason or r0_reason)
                except Exception as exc:
                    logger.debug("System2 retry Stage-2 crop skipped: %s", exc)
            still_valid = (
                located is not None
                and self.goal_active
                and not self.stop_event.is_set()
                and self._goal_epoch == epoch_at_start
                and (self.latest_snapshot is None or self.latest_snapshot.window_title == window_at_start)
            )
            if located is not None and not still_valid:
                logger.info("Discarding stale System2 click for '%s'.", decision.target_label)
            if still_valid and located is not None:
                rx, ry, r_reason = located
                retry_obs = LiveObservation(
                    screen_summary=f"System2 precision retry: {r_reason}",
                    suggested_action=decision.action,
                    target_description=decision.target_label,
                    x_norm=rx,
                    y_norm=ry,
                    confidence=0.95,
                )
                retry_dec = self.decisions_model.decide(self.goal, next_snapshot, retry_obs, self.history)
                if retry_dec.safety_tier == SafetyTier.SAFE and retry_dec.action == decision.action:
                    ok2, note2 = await asyncio.to_thread(self.bridge.execute, retry_dec, next_snapshot)
                    await asyncio.sleep(0.30)
                    retry_snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                    self.latest_snapshot = retry_snap
                    self._last_sent_cursor_px = retry_snap.cursor_px
                    await session.send_realtime_input(
                        video=types.Blob(data=retry_snap.som_jpeg_bytes, mime_type="image/jpeg")
                    )
                    state_changed = snapshots_differ(next_snapshot, retry_snap)
                    next_snapshot = retry_snap
                    exec_note = f"{exec_note} -> System2 retry ({rx},{ry}): {note2}"
                    ok = ok2

        attempt_line = (
            f"Step {self.goal_step_count}: {exec_note} "
            f"(ok={ok}, state_changed={state_changed}, active_window='{next_snapshot.window_title}')"
        )
        self._goal_attempts.append(attempt_line)
        self.telemetry.record(
            action=decision.action.value,
            target=decision.target_label or decision.app_or_url or "",
            status="NO_EFFECT" if (ok and not state_changed) else ("EXECUTED" if ok else "FAILED"),
            observation_ms=obs_ms,
            decision_ms=dec_ms,
            inference_ms=inf_ms,
            dispatch_ms=exec_ms,
            app_response_ms=settle_ms,
        )

        no_effect = (
            ok
            and not state_changed
            and decision.action in {
                ActionType.CLICK,
                ActionType.DOUBLE_CLICK,
                ActionType.RIGHT_CLICK,
                ActionType.HOTKEY,
                ActionType.TYPE,
                ActionType.DRAG,
                ActionType.SCROLL,
            }
        )
        status_str = "ALREADY_SELECTED" if is_uia_already_selected else ("NO_EFFECT" if no_effect else ("EXECUTED" if ok else "FAILED"))
        already_selected = is_uia_already_selected
        if no_effect:
            self._goal_had_friction = True
            logger.warning("Action had NO_EFFECT (zero pixel & DOM change): %s", exec_note)
            # Instant 0ms local modal explanation (saves System 2 quota & avoids 429s!)
            if getattr(next_snapshot, "modal_dialog_title", ""):
                exec_note += f" | MODAL_ACTIVE: '{next_snapshot.modal_dialog_title}' is blocking input — handle this dialog first!"
            # Freefall-style `check` step using CLEAN unannotated image (max 1 System 2 verify per step)
            elif self.system2 is not None and s2_calls_used == 0:
                s2_calls_used += 1
                try:
                    ver = await asyncio.wait_for(
                        self.system2.inspect_and_verify_screen(
                            jpeg_bytes=_grounding_jpeg(next_snapshot),
                            question=(
                                f"The agent just executed '{decision.action.value}' on "
                                f"'{decision.target_label or decision.target_description}' but the screen did not change. "
                                f"Did the action register (or is that tool/button/color ALREADY selected/active)? "
                                f"If not, what is blocking it and what should be done instead? "
                                f"Goal: {self.goal}"
                            ),
                            goal=self.goal or self.last_user_utterance,
                            window_title=next_snapshot.window_title,
                        ),
                        timeout=6.0,
                    )
                    if ver:
                        obs_txt = str(ver.get("observation", ""))
                        obs_low = obs_txt.lower()
                        if decision.action == ActionType.CLICK and any(
                            p in obs_low for p in ("already selected", "currently selected", "already active", "currently active", "is selected", "is already highlighted")
                        ):
                            already_selected = True
                            status_str = "ALREADY_SELECTED"
                            self._consecutive_no_effect = max(0, self._consecutive_no_effect - 1)
                        exec_note += f" | System2 verify: {obs_txt}"
                        if ver.get("recommended_next_step"):
                            exec_note += f" | Next: {ver.get('recommended_next_step')}"
                        if ver.get("target_x_norm") is not None:
                            exec_note += (
                                f" | Suggested target ({ver['target_x_norm']},{ver['target_y_norm']})"
                            )
                except asyncio.TimeoutError:
                    logger.debug("System2 NO_EFFECT verification timed out.")
                except Exception as exc:
                    logger.debug("System2 NO_EFFECT verification skipped: %s", exc)
        return {
            "status": status_str,
            "note": exec_note,
            "state_changed": state_changed,
            "warning": (
                "That tool/button/color is already selected — do NOT click it again; proceed directly to the next action on the canvas/workspace."
                if already_selected
                else (
                    "ZERO screen change detected — your action did NOT register! "
                    "Do NOT claim it worked or keep repeating the same input. Look at the latest screenshot: "
                    "if a game shows a pause menu / 'Back to game' / Resume / Start button, dismiss that first; "
                    "in a browser page click inside the content/canvas once, then use a different key or target."
                    if no_effect
                    else ""
                )
            ),
            "plan_status": self.plan_manager.format_compact_banner(next_snapshot),
            "recent_attempts": self._goal_attempts[-5:],
            "app_profile": (
                self.interface_mapper.passive_discover(next_snapshot).to_compact_summary()
                if hasattr(self, "interface_mapper")
                else ""
            ),
            "world_state_digest": (
                self.state_compactor.maybe_compact(self.goal_step_count, self._goal_attempts)
                or self.state_compactor.state.to_compact_text()
            ),
            "playbook_rules": self.system2.memory.retrieve_for_context(next_snapshot.window_title, self.goal, limit=4) if self.system2 else [],
            "app_notes": self.app_notes.format_for_window(next_snapshot.window_title),
            "remembered_rules": (
                self.episodic_memory.format_for_context(
                    self.goal or self.last_user_utterance,
                    normalize_app_key(next_snapshot.window_title),
                    limit=6,
                )
                if hasattr(self, "episodic_memory")
                else ""
            ),
            "elements": next_snapshot.compact_element_table(),
        }

    async def _resolve_pending_confirmation(
        self,
        session: Any,
        approved: bool,
        note: str,
    ) -> Dict[str, Any]:
        if self.pending_decision is None or self.pending_snapshot is None:
            return {"status": "NO_PENDING_ACTION"}

        decision = self.pending_decision
        snapshot = self.pending_snapshot
        self.pending_decision = None
        self.pending_snapshot = None
        self._question_over()

        if not approved:
            self.goal_active = False
            self._goal_epoch += 1
            return {"status": "CANCELLED_BY_USER", "note": note or "User denied confirmation."}

        if time.monotonic() - float(getattr(self, "_pending_decision_ts", 0.0)) > 5.0:
            # A question may wait for minutes now. Give the keyboard back to their app, and act only if that page is still there.
            if hasattr(self.bridge, "leave_own_overlay"):
                await asyncio.to_thread(self.bridge.leave_own_overlay)
            now, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
            if now.window_title != snapshot.window_title:
                self.latest_snapshot = now
                self._said_yes_to = (f"{decision.action.value} {decision.target_label}", time.monotonic())
                return {
                    "status": "SCREEN_CHANGED",
                    "note": f"The user said yes, but '{now.window_title}' is in front now instead of '{snapshot.window_title}'. Nothing was done. "
                            "Go back there and do the step again; they won't be asked again for it.",
                    "elements": now.compact_element_table(),
                }

        ok, exec_note = await asyncio.to_thread(self.bridge.execute, decision, snapshot)
        await asyncio.sleep(0.35)
        next_snapshot, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
        self.latest_snapshot = next_snapshot
        self._last_sent_cursor_px = next_snapshot.cursor_px
        await session.send_realtime_input(
            video=types.Blob(data=next_snapshot.som_jpeg_bytes, mime_type="image/jpeg")
        )
        if self.history:
            self.history[-1].executed = ok
            self.history[-1].execution_note = f"User approved: {exec_note}"
            self._log_step(self.history[-1], next_snapshot.dom_hash)

        state_changed = snapshots_differ(snapshot, next_snapshot)
        return {
            "status": "EXECUTED" if ok else "FAILED",
            "note": exec_note,
            "state_changed": state_changed,
            "elements": next_snapshot.compact_element_table(),
        }

    def _log_step(self, record: StepRecord, next_dom_hash: str) -> None:
        if isinstance(self.decisions_model, HybridDecisionsModel):
            self.decisions_model.log_trajectory(self.goal, record, next_dom_hash)