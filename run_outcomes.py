"""One line per finished run in logs/outcomes.jsonl: what was asked, how it ended, how long it took.

`claimed_done` is the agent's own opinion. Only the exam (exam.py) adds an independent verdict.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_lock = threading.Lock()


def log_outcome(log_file: str | Path, **fields: Any) -> None:
    """Append one outcome record. Never raises: logging must not break a run."""
    rec = {"timestamp": round(time.time(), 3), **fields}
    try:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        with _lock, p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        logger.warning("Outcome not recorded: %s", exc)
