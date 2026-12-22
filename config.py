"""Application configuration loaded from environment variables and CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

from app_paths import data_dir, is_installed
from gemini_keys import keys_from_env
from key_store import load_keys


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    api_key: str
    # every Gemini key in .env (GEMINI_API_KEY, GEMINI_API_KEY_2..10 or GEMINI_API_KEYS), the first one first; the
    # planner goes on with the next key when one key's daily quota for a model is spent
    api_keys: tuple = ()
    model: str = "gemini-4-live"
    system2_model: str = "gemini-3.1-flash-lite"
    planner_model: str = "gemini-3.1-flash-lite"
    decision2_model: str = "gemini-decision-2"
    primary_driver: str = "decision2"  # decision2 | live
    omniparser_url: str = ""
    openrouter_api_key: str = ""
    openrouter_vision_model: str = "nvidia/nemotron-3.5-super-vl:free"
    enable_decision2_realtime: bool = True
    plan_programs: bool = True  # plan several steps at once, carry them out and check them locally (program_loop.py)
    explore_apps: bool = True  # look through the menus of an app that is new to the agent while the planner thinks (explore.py)
    predict_next: bool = True  # guess the next requests and plan their first step ahead (predictor.py)
    verify_mark_done: bool = True
    best_of_n_grounding: bool = True
    enable_system2: bool = True
    system2_pre_aim_spatial: bool = True
    playbook_path: str = "memory/playbook.json"
    workflows_path: str = "memory/workflows.json"
    enable_browser_dom: bool = True
    cdp_port: int = 9222
    extension_port: int = 9223
    mouse_speed: str = "normal"  # slow | normal | fast
    execution_mode: str = "drive"  # drive | guide | dry_run
    private_app: str = ""  # if set, masks everything outside this app window
    exclude_apps: str = ""  # comma-separated window titles to black out from every frame
    app_notes_path: str = "memory/app_notes.json"
    episodic_db_path: str = "memory/episodic.db"
    mcp_servers_path: str = "mcp_servers.json"
    enable_local_ocr: bool = True
    local_grounder_url: str = ""  # Optional OpenAI-compatible UI-TARS / Ollama / vLLM endpoint
    local_grounder_model: str = ""  # e.g. ByteDance-Seed/UI-TARS-1.5-7B
    telemetry_dir: str = "logs/telemetry"
    thinking_level: str = "minimal"  # minimal | low | medium | high
    voice_name: str = "Aoede"
    voice_mode: bool = True
    microphone: str = ""  # name of the microphone to use; empty = the one Windows uses
    dry_run: bool = False
    monitor_index: int = 1
    max_frame_width: int = 1280
    jpeg_quality: int = 72
    frame_poll_interval_sec: float = 1.0
    active_frame_interval_sec: float = 0.40  # ~2.5 pictures a second while task is active
    frame_diff_threshold: float = 0.018
    max_elements: int = 90
    adaptive_settle: bool = True
    snapshot_reuse_max_age_sec: float = 0.35
    max_steps: int = 200
    trajectory_log_dir: str = "logs/trajectories"

    @classmethod
    def from_env(cls) -> "AppConfig":
        if is_installed():
            load_dotenv(data_dir() / ".env")  # optional: only there if someone made it
        else:
            load_dotenv()
        keys = keys_from_env(saved=load_keys())
        thinking = os.getenv("THINKING_LEVEL", "minimal").strip().lower()
        if thinking not in {"minimal", "low", "medium", "high"}:
            thinking = "minimal"
        mspeed = os.getenv("MOUSE_SPEED", "normal").strip().lower()
        if mspeed not in {"slow", "normal", "fast"}:
            mspeed = "normal"
        return cls(
            api_key=keys[0] if keys else "",
            api_keys=tuple(keys),
            model=os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live").strip(),
            system2_model=os.getenv("SYSTEM2_MODEL", "gemini-3.1-flash-lite").strip(),
            planner_model=os.getenv("PLANNER_MODEL", "gemini-3.1-flash-lite").strip(),
            decision2_model=os.getenv("DECISION2_MODEL", "gemini-decision-2").strip(),
            primary_driver=os.getenv("PRIMARY_DRIVER", "decision2").strip().lower(),
            omniparser_url=os.getenv("OMNIPARSER_URL", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_vision_model=os.getenv("OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free").strip(),
            enable_decision2_realtime=_as_bool(os.getenv("ENABLE_DECISION2_REALTIME"), True),
            plan_programs=_as_bool(os.getenv("PLAN_PROGRAMS"), True),
            explore_apps=_as_bool(os.getenv("EXPLORE_APPS"), True),
            predict_next=_as_bool(os.getenv("PREDICT_NEXT"), True),
            verify_mark_done=_as_bool(os.getenv("VERIFY_MARK_DONE"), True),
            best_of_n_grounding=_as_bool(os.getenv("BEST_OF_N_GROUNDING"), True),
            enable_system2=_as_bool(os.getenv("ENABLE_SYSTEM2"), True),
            system2_pre_aim_spatial=_as_bool(os.getenv("SYSTEM2_PRE_AIM_SPATIAL"), True),
            playbook_path=os.getenv("PLAYBOOK_PATH", "memory/playbook.json").strip(),
            workflows_path=os.getenv("WORKFLOWS_PATH", "memory/workflows.json").strip(),
            enable_browser_dom=_as_bool(os.getenv("ENABLE_BROWSER_DOM"), True),
            cdp_port=int(os.getenv("CDP_PORT", "9222")),
            extension_port=int(os.getenv("EXTENSION_PORT", "9223")),
            mouse_speed=mspeed,
            execution_mode=os.getenv("EXECUTION_MODE", "drive").strip().lower(),
            private_app=os.getenv("PRIVATE_APP", "").strip(),
            exclude_apps=os.getenv("EXCLUDE_APPS", "").strip(),
            app_notes_path=os.getenv("APP_NOTES_PATH", "memory/app_notes.json").strip(),
            episodic_db_path=os.getenv("EPISODIC_DB_PATH", "memory/episodic.db").strip(),
            mcp_servers_path=os.getenv("MCP_SERVERS_PATH", "mcp_servers.json").strip(),
            enable_local_ocr=_as_bool(os.getenv("ENABLE_LOCAL_OCR"), True),
            local_grounder_url=os.getenv("LOCAL_GROUNDER_URL", "").strip(),
            local_grounder_model=os.getenv("LOCAL_GROUNDER_MODEL", "").strip(),
            telemetry_dir=os.getenv("TELEMETRY_DIR", "logs/telemetry").strip(),
            thinking_level=thinking,
            voice_name=os.getenv("VOICE_NAME", "Aoede").strip(),
            voice_mode=_as_bool(os.getenv("VOICE_MODE"), True),
            microphone=os.getenv("MICROPHONE", "").strip(),
            dry_run=_as_bool(os.getenv("DRY_RUN"), False),
            monitor_index=int(os.getenv("MONITOR_INDEX", "1")),
            max_frame_width=int(os.getenv("MAX_FRAME_WIDTH", "1280")),
            jpeg_quality=int(os.getenv("JPEG_QUALITY", "72")),
            frame_poll_interval_sec=float(os.getenv("FRAME_POLL_INTERVAL_SEC", "1.0")),
            active_frame_interval_sec=float(os.getenv("ACTIVE_FRAME_INTERVAL_SEC", "0.40")),
            frame_diff_threshold=float(os.getenv("FRAME_DIFF_THRESHOLD", "0.018")),
            max_elements=int(os.getenv("MAX_ELEMENTS", "90")),
            adaptive_settle=_as_bool(os.getenv("ADAPTIVE_SETTLE"), True),
            snapshot_reuse_max_age_sec=float(os.getenv("SNAPSHOT_REUSE_MAX_AGE_SEC", "0.35")),
            max_steps=int(os.getenv("MAX_STEPS", "200")),
            trajectory_log_dir=os.getenv("TRAJECTORY_LOG_DIR", "logs/trajectories"),
        )
