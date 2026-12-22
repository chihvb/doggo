"""CLI entry point for the full-PC Windows Gemini 4 Live + Decisions Model computer-use agent."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import app_link
import win_input
from audio_io import AudioIO
from avatar_overlay import FloatingAvatarOverlay
from browser_dom import BrowserDOMClient
from human_guard import HumanInputGuard
from screen_hud import ScreenHUD
from telemetry_and_notes import run_doctor
from config import AppConfig
from live_agent import LiveComputerUseAgent
from system2_learner import System2Advisor
from win_bridge import WindowsBridge
from workflow_recorder import WorkflowLibrary, WorkflowRecorder


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-PC Windows Computer Use powered solely by Gemini 4 Live + Decisions Model"
    )
    parser.add_argument(
        "--goal",
        type=str,
        default="",
        help="Initial task goal (optional in voice mode; you can also speak or type new goals anytime).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable microphone streaming and run in terminal text mode.",
    )
    parser.add_argument(
        "--speaker",
        action="store_true",
        help="Enable spoken audio replies in addition to the floating text bubble (off by default).",
    )
    parser.add_argument(
        "--ptt",
        action="store_true",
        help="Push-to-Talk mode: hold F8 to speak, release to mute (ideal when playing music/videos).",
    )
    parser.add_argument(
        "--no-system2",
        action="store_true",
        help="Disable gemini-flash-latest precision fallback, workflow generalization, and continual playbook learning.",
    )
    parser.add_argument(
        "--no-avatar",
        action="store_true",
        help="Disable the floating desktop avatar and live text bubble.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log chosen actions without performing real mouse clicks or keystrokes.",
    )
    parser.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Override THINKING_LEVEL for gemini-4-live (default: minimal for fastest actions).",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run Freefall-style setup diagnostics (API key, Gemini ping, mic, screen capture, extension) and exit.",
    )
    parser.add_argument(
        "--mode",
        choices=["drive", "background", "guide", "dry_run"],
        default=None,
        help="Execution mode: drive (autonomous), guide (teach/annotate only), or dry_run (preview only).",
    )
    parser.add_argument(
        "--driver",
        choices=["live", "decision2"],
        default=None,
        help="Primary execution driver (default: PRIMARY_DRIVER env / decision2).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum steps for Decision2Driver (use 0 for infinite loop until stopped).",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Run as a stdio Model Context Protocol (MCP) server for Claude Code / Cursor / Codex CLI.",
    )
    parser.add_argument(
        "--exclude-app",
        type=str,
        default="",
        help="Comma-separated window titles to black out from every screenshot (e.g. '1Password,Bitwarden').",
    )
    parser.add_argument(
        "--private-app",
        type=str,
        default="",
        help="Single-app Private Mode: mask everything outside this app window title.",
    )
    parser.add_argument(
        "--mouse-speed",
        choices=["slow", "normal", "fast"],
        default=None,
        help="Mouse glide speed: slow (easy to watch), normal (default), or fast.",
    )
    parser.add_argument(
        "--cdp-port",
        type=int,
        default=None,
        help="Chrome/Edge DevTools Protocol port for live browser DOM reading (default: 9222).",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="1-based Windows monitor index to capture (default: 1).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def _dog_settings(config: AppConfig) -> Path:
    """Where the dog keeps his size and his place between starts."""
    return Path(config.workflows_path).with_name("dog.json")


def _clear_way(overlay: FloatingAvatarOverlay):
    """Before a click: neither the app's window nor the dog may be in front of what is clicked."""
    def go(x: int, y: int) -> None:
        app_link.step_aside(x, y)
        overlay.make_way(x, y)

    return go


def _register_hotkeys(
    agent: LiveComputerUseAgent,
    audio_io: AudioIO | None,
    overlay: FloatingAvatarOverlay | None,
    ptt_mode: bool,
    loop: asyncio.AbstractEventLoop,
) -> None:
    try:
        import keyboard  # type: ignore

        keyboard.add_hotkey(
            "ctrl+alt+esc",
            lambda: loop.call_soon_threadsafe(agent.request_stop),
        )
        keyboard.add_hotkey(
            "f6",
            lambda: loop.call_soon_threadsafe(agent.toggle_manual_pause),
        )
        if overlay is not None:
            keyboard.add_hotkey("f7", overlay.toggle_text_chat)
        keyboard.add_hotkey(
            "f9",
            lambda: loop.call_soon_threadsafe(
                lambda: asyncio.create_task(agent.trigger_toggle_record())
            ),
        )
        keyboard.add_hotkey(
            "f10",
            lambda: loop.call_soon_threadsafe(
                lambda: asyncio.create_task(agent.trigger_play_workflow())
            ),
        )
        if audio_io is not None:
            if ptt_mode:
                def _on_f8_down(_e):
                    if not audio_io.ptt_active:
                        audio_io.set_ptt_active(True)
                        if overlay is not None:
                            overlay.set_state("listening", "Speaking (F8 held)...")

                def _on_f8_up(_e):
                    if audio_io.ptt_active:
                        audio_io.set_ptt_active(False)
                        if overlay is not None:
                            overlay.set_state("ptt_idle", "Hold F8 to talk")

                keyboard.on_press_key("f8", _on_f8_down)
                keyboard.on_release_key("f8", _on_f8_up)
                logging.getLogger(__name__).info(
                    "Hotkeys active: hold F8 to talk, F9 to record/stop, F10 to play workflow, Ctrl+Alt+Esc to stop."
                )
            else:
                def _toggle_f8():
                    is_muted = audio_io.toggle_mute()
                    if overlay is not None:
                        if is_muted:
                            overlay.set_state("muted", "Mic muted — click orb or press F8")
                        else:
                            overlay.set_state("listening", "Mic live — listening...")

                keyboard.add_hotkey("f8", _toggle_f8)
                logging.getLogger(__name__).info(
                    "Hotkeys active: F8 mute/unmute, F9 record/stop, F10 play workflow, Ctrl+Alt+Esc stop."
                )
        else:
            logging.getLogger(__name__).info(
                "Hotkeys active: F9 record/stop, F10 play workflow, Ctrl+Alt+Esc stop."
            )
    except Exception as exc:
        logging.getLogger(__name__).warning("Global hotkeys unavailable (%s). Use Ctrl+C to stop.", exc)


async def _async_main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = AppConfig.from_env()
    if args.no_audio:
        config.voice_mode = False
    if args.dry_run:
        config.dry_run = True
    if args.thinking_level:
        config.thinking_level = args.thinking_level
    if args.monitor is not None:
        config.monitor_index = args.monitor
    if args.cdp_port is not None:
        config.cdp_port = args.cdp_port
    if args.mouse_speed:
        config.mouse_speed = args.mouse_speed
    if args.mode:
        config.execution_mode = args.mode
    if args.private_app:
        config.private_app = args.private_app
    if args.exclude_app:
        config.exclude_apps = args.exclude_app
    if args.doctor:
        sys.exit(run_doctor(config))
    if args.mcp:
        # Keep stdout 100% pure JSON-RPC 2.0 for Antigravity / MCP clients!
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            stream=sys.stderr,
            force=True,
        )
        from mcp_server import DesktopMCPServer
        bdom = BrowserDOMClient(port=config.cdp_port, extension_port=config.extension_port, enabled=config.enable_browser_dom)
        mbridge = WindowsBridge(monitor_index=config.monitor_index, dry_run=config.dry_run, browser_dom=bdom, execution_mode=config.execution_mode, private_app=config.private_app, exclude_apps=config.exclude_apps)
        try:
            DesktopMCPServer(bridge=mbridge).serve_stdio()
        finally:
            mbridge.close()
        return

    if not config.api_key:
        app_link.tell("problem", kind="key", text="I need a Gemini key before I can start.")
        print("Error: there is no Gemini key. Start the app (launcher_gui.py) and enter one, or put GEMINI_API_KEY in .env.")
        sys.exit(1)

    selected_driver = (args.driver or getattr(config, "primary_driver", "decision2")).strip().lower()
    if selected_driver == "decision2" and (args.driver == "decision2" or (args.goal and args.no_audio)):
        if not args.goal:
            print("Error: --driver decision2 requires --goal \"...\"")
            sys.exit(1)
        from decision2_driver import Decision2Driver
        from safety_gate import RunControl, ask_user_dialog

        bdom = BrowserDOMClient(port=config.cdp_port, extension_port=config.extension_port, enabled=config.enable_browser_dom)
        dbridge = WindowsBridge(
            monitor_index=config.monitor_index,
            max_frame_width=config.max_frame_width,
            jpeg_quality=config.jpeg_quality,
            max_elements=config.max_elements,
            dry_run=config.dry_run,
            browser_dom=bdom,
            mouse_speed=config.mouse_speed,
            execution_mode=config.execution_mode,
            private_app=config.private_app,
            exclude_apps=config.exclude_apps,
        )

        overlay_d2: FloatingAvatarOverlay | None = None
        if not args.no_avatar:
            overlay_d2 = FloatingAvatarOverlay(initial_mode=config.execution_mode, settings_path=_dog_settings(config))
            overlay_d2.start()
            win_input.make_way = _clear_way(overlay_d2)
            overlay_d2.set_state("thinking", "")

        def _print_step(s) -> None:
            print(
                f"STEP {s.step:2d} [{s.source:9s}] {s.action:12s} {s.target[:36]:36s} "
                f"ok={str(s.ok):5s} chg={str(s.state_changed):5s} p_done={s.goal_done_prob:.2f} "
                f"{s.latency_ms:5.0f}ms | {s.note[:60]}",
                flush=True,
            )
            if overlay_d2 is not None:
                # Switch pose silently while working — NO text bubble clutter unless addressing owner!
                pose = "thinking" if s.source == "escalated" else "acting"
                overlay_d2.set_state(pose, "")

        effective_max_steps = (
            args.max_steps
            if args.max_steps is not None
            else min(80, max(5, config.max_steps))
        )
        driver = Decision2Driver(
            bridge=dbridge,
            api_key=config.api_key,
            api_keys=list(getattr(config, "api_keys", ()) or ()),
            decision2_model=config.decision2_model,
            escalation_model=getattr(config, "planner_model", "gemini-3.1-flash-lite"),
            max_steps=effective_max_steps,
            trajectory_log_dir=config.trajectory_log_dir,
            omniparser_url=getattr(config, "omniparser_url", ""),
            local_grounder_url=getattr(config, "local_grounder_url", ""),
            local_grounder_model=getattr(config, "local_grounder_model", ""),
            openrouter_api_key=getattr(config, "openrouter_api_key", ""),
            openrouter_vision_model=getattr(config, "openrouter_vision_model", "nvidia/nemotron-3.5-super-vl:free"),
            on_step=_print_step,
            confirm_action=ask_user_dialog,
            programs=bool(getattr(config, "plan_programs", False)),
            explore_apps=bool(getattr(config, "explore_apps", False)),
        )
        print("Controls: Esc twice or Ctrl+Alt+Esc = stop | move the mouse = pause for 3s.")
        try:
            with RunControl(dbridge) as ctl:
                res = driver.run_goal(args.goal, stop_check=ctl.should_stop, pause_check=ctl.should_pause)
            print(f"DONE={res.done} steps={res.steps} elapsed={res.elapsed_sec}s reason={res.reason}")
            if overlay_d2 is not None:
                if res.done:
                    overlay_d2.set_state("done", f"Done in {res.steps} steps ({res.elapsed_sec}s).")
                else:
                    overlay_d2.set_state("speaking", f"Stopped: {res.reason[:80]}")
                import time as _t
                _t.sleep(3.5)
            sys.exit(0 if res.done else 1)
        finally:
            if overlay_d2 is not None:
                overlay_d2.stop()
            driver.close()
            dbridge.close()

    loop = asyncio.get_running_loop()
    screen_hud: ScreenHUD | None = None
    if not args.no_avatar:
        screen_hud = ScreenHUD()
        screen_hud.start()

    human_guard = HumanInputGuard(
        on_human_takeover=lambda: loop.call_soon_threadsafe(agent.handle_human_takeover),
        on_double_esc=lambda: loop.call_soon_threadsafe(agent.handle_double_esc),
    )

    browser_dom = BrowserDOMClient(
        port=config.cdp_port,
        extension_port=config.extension_port,
        enabled=config.enable_browser_dom,
    )
    bridge = WindowsBridge(
        monitor_index=config.monitor_index,
        max_frame_width=config.max_frame_width,
        jpeg_quality=config.jpeg_quality,
        max_elements=config.max_elements,
        dry_run=config.dry_run,
        browser_dom=browser_dom,
        screen_hud=screen_hud,
        human_guard=human_guard,
        mouse_speed=config.mouse_speed,
        execution_mode=config.execution_mode,
        private_app=config.private_app,
        exclude_apps=config.exclude_apps,
    )

    audio_io: AudioIO | None = None
    if config.voice_mode:
        audio_io = AudioIO(
            loop=loop,
            speaker_enabled=args.speaker,
            ptt_mode=args.ptt,
            microphone=config.microphone,
        )

    workflow_library = WorkflowLibrary(path=config.workflows_path)
    latest_wf = workflow_library.get_latest()

    overlay: FloatingAvatarOverlay | None = None
    agent: LiveComputerUseAgent

    if not args.no_avatar:
        overlay = FloatingAvatarOverlay(
            on_stop=lambda: loop.call_soon_threadsafe(agent.request_stop),
            on_toggle_pause=lambda: agent.toggle_manual_pause(),
            on_cancel_task=lambda: loop.call_soon_threadsafe(agent.handle_double_esc),
            on_toggle_mute=(audio_io.toggle_mute if audio_io is not None else None),
            on_toggle_record=lambda: loop.call_soon_threadsafe(
                lambda: asyncio.create_task(agent.trigger_toggle_record())
            ),
            on_play_workflow=lambda: loop.call_soon_threadsafe(
                lambda: asyncio.create_task(agent.trigger_play_workflow())
            ),
            on_send_text=lambda txt: loop.call_soon_threadsafe(
                lambda t=txt: asyncio.create_task(agent.send_user_text(t))
            ),
            on_typing_activity=lambda active: loop.call_soon_threadsafe(
                (lambda: agent.note_user_steering("typing", hold_sec=2.5))
                if active
                else agent.clear_user_steering
            ),
            on_cycle_mode=lambda: agent.cycle_execution_mode(),
            on_confirm_action=lambda ok: loop.call_soon_threadsafe(
                lambda a=ok: asyncio.create_task(agent.handle_physical_confirm(a))
            ),
            initial_mode=config.execution_mode,
            ptt_mode=args.ptt,
            initial_workflow_name=(latest_wf.name if latest_wf else ""),
            settings_path=_dog_settings(config),
        )
        overlay.start()
        win_input.make_way = _clear_way(overlay)

    recorder = WorkflowRecorder(
        bridge=bridge,
        on_event_count=(
            (lambda cnt: overlay.set_recording(True, cnt)) if overlay is not None else None
        ),
    )

    system2: System2Advisor | None = None
    if config.enable_system2 and not args.no_system2:
        system2 = System2Advisor(
            api_key=config.api_key,
            model=config.system2_model,
            playbook_path=config.playbook_path,
        )

    agent = LiveComputerUseAgent(
        config=config,
        bridge=bridge,
        overlay=overlay,
        audio_io=audio_io,
        system2=system2,
        workflow_recorder=recorder,
        workflow_library=workflow_library,
        screen_hud=screen_hud,
        human_guard=human_guard,
    )
    human_guard.start()
    _register_hotkeys(agent, audio_io, overlay, args.ptt, loop)

    print(f"Doggo is awake (gemini-4-live + Multimodal System 2 + Browser DOM: {browser_dom.status_label()}).")
    print("Controls: Move mouse = instant pause | Escx2 = cancel task | F7 = Type | F8 = Mute | F9 = Rec | F10 = Play | Ctrl+Alt+Esc = Exit.")
    if args.ptt:
        print("Push-to-Talk ON: hold F8 to speak | F9 or [REC] to record | F10 or [PLAY] to automate | Ctrl+Alt+Esc exit.\n")
    else:
        print(("Mic LIVE" if config.voice_mode else "Mic OFF, typing only") + " | F8 mute | F9/[REC] record | F10/[PLAY] automate | Ctrl+Alt+Esc exit.\n")
    try:
        await agent.run(initial_goal=args.goal)
    finally:
        if recorder.is_recording:
            recorder.stop()
        human_guard.stop()
        if screen_hud is not None:
            screen_hud.stop()
        if overlay is not None:
            overlay.stop()


if __name__ == "__main__":
    try:
        asyncio.run(_async_main())
    except KeyboardInterrupt:
        print("\nStopped by user.")