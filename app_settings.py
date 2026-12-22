"""The choices a person makes in the app, and what they mean for the agent's start."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from app_paths import data_dir

SETTINGS_FILE = "launcher_settings.json"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "mode": "drive",          # drive | background | guide | dry_run
    "ask_before": "serious",  # serious | pay | careful (approvals.py)
    "talk": "open",           # open (always listening) | hold (hold F8) | type (microphone off)
    "microphone": "",         # empty = the one Windows uses
    "speaker": False,         # answer out loud as well
    "mouse_speed": "normal",  # fast | normal | slow
    "thinking_level": "minimal",
    "exclude_apps": "1Password,Bitwarden,KeePass,LastPass",
    "private_app": "",
    "predict_next": True,
    "explore_apps": True,
    "step_aside": True,       # the window goes to the taskbar when the dog is awake
    "theme": "system",        # system | light | dark
    "welcomed": False,
}


def load_settings(base: Optional[Path] = None) -> Dict[str, Any]:
    data = dict(DEFAULT_SETTINGS)
    try:
        saved = json.loads((Path(base or data_dir()) / SETTINGS_FILE).read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            data.update(saved)
    except (OSError, ValueError):
        pass
    if data["mode"] == "ptt":  # the old launcher kept "hold a key to talk" as a mode
        data.update(mode="drive", talk="hold")
    return data


def save_settings(data: Dict[str, Any], base: Optional[Path] = None) -> bool:
    path = Path(base or data_dir()) / SETTINGS_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def build_agent_args(settings: Dict[str, Any]) -> List[str]:
    args = [
        "--thinking-level", str(settings.get("thinking_level", "minimal")),
        "--mouse-speed", str(settings.get("mouse_speed", "normal")),
    ]
    talk, mode = str(settings.get("talk", "open")), str(settings.get("mode", "drive"))
    if talk == "type":
        args.append("--no-audio")
    elif talk == "hold" or mode == "ptt":
        args.append("--ptt")
    if mode in ("background", "guide"):
        args.extend(["--mode", mode])
    elif mode == "dry_run":
        args.append("--dry-run")
    excluded = str(settings.get("exclude_apps", "")).strip()
    if excluded:
        args.extend(["--exclude-app", excluded])
    private = str(settings.get("private_app", "")).strip()
    if private:
        args.extend(["--private-app", private])
    if settings.get("speaker"):
        args.append("--speaker")
    return args


def agent_env(settings: Dict[str, Any]) -> Dict[str, str]:
    """Settings that have no start option. Only what differs from the defaults, so .env keeps its say."""
    env: Dict[str, str] = {}
    if settings.get("microphone"):
        env["MICROPHONE"] = str(settings["microphone"])
    if settings.get("predict_next") is False:
        env["PREDICT_NEXT"] = "false"
    if settings.get("ask_before", "serious") != "serious":
        env["ASK_BEFORE"] = str(settings["ask_before"])
    if settings.get("explore_apps") is False:
        env["EXPLORE_APPS"] = "false"
    return env
