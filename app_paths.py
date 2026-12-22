"""Where the program keeps its things.

Run from source, everything stays in the project folder, next to the code. The installed app may not write next to
its code, so it keeps settings, keys, memory and logs in a folder of the Windows user: %LOCALAPPDATA%\\Doggo.
DOGGO_DATA_DIR names another folder (for tests, or for a second, separate dog).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List

APP_NAME = "Doggo"
VERSION = "0.1.0"
LOG_DAYS = 14


def is_installed() -> bool:
    """True in the packaged app."""
    return bool(getattr(sys, "frozen", False))


def code_dir() -> Path:
    """The program's own read-only files: pictures, the browser extension."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def data_dir() -> Path:
    """What belongs to the person: settings, keys, memory, logs."""
    named = os.environ.get("DOGGO_DATA_DIR", "").strip()
    if named:
        return Path(named)
    if is_installed():
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    return Path(__file__).resolve().parent


def enter_data_dir() -> Path:
    """Make the data folder the current one: memory/ and logs/ are named relative to it everywhere."""
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    return folder


def tidy_logs(folder: Path, days: float = LOG_DAYS) -> int:
    """Delete what is older than `days` in the logs of an installed app (they contain pictures of the screen).
    Run from source nothing is ever deleted. Returns how many files went."""
    logs = folder / "logs"
    if not is_installed() or not logs.is_dir() or logs.is_symlink():
        return 0
    oldest, gone = time.time() - days * 86400, 0
    for here, folders, files in os.walk(logs, topdown=False):  # does not follow links
        for name in files:
            path = Path(here) / name
            try:
                if name != "model_quota.json" and path.lstat().st_mtime < oldest:
                    path.unlink()
                    gone += 1
            except OSError:
                pass  # in use
        for name in folders:
            try:
                (Path(here) / name).rmdir()  # only when it is empty
            except OSError:
                pass
    return gone


def script_command(script: str) -> List[str]:
    """The command that runs a Python file. The packaged app has no python.exe: it runs the file itself."""
    return [sys.executable, "--run-script", script] if is_installed() else [sys.executable, "-B", script]
