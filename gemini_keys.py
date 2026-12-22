"""Several Gemini API keys, used in turn.

Enter them in the app (key_store.py), or put up to 10 keys in .env: GEMINI_API_KEY (the first), then GEMINI_API_KEY_2 ... GEMINI_API_KEY_10 (or a
comma-separated GEMINI_API_KEYS). A model keeps answering on one key until that key's daily quota for it is
spent; then the same model goes on with the next key, so the planner changes model only when every key is spent.

Keys are never logged or written anywhere. The quota note (logs/model_quota.json) names a key by a short hash of
it and keeps, for each model and key, when its daily quota comes back, so every run skips spent keys at once.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from app_paths import data_dir

logger = logging.getLogger(__name__)

QUOTA_FILE = data_dir() / "logs" / "model_quota.json"
MAX_KEYS = 10


def keys_from_env(first: str = "", saved: Iterable[str] = ()) -> List[str]:
    """The Gemini keys, in order, without repeats: `first`, then .env's GEMINI_API_KEY, GEMINI_API_KEY_1..10 and
    GEMINI_API_KEYS, then the ones `saved` in the app. The example text of .env.example is not a key."""
    raw: List[str] = [first, os.getenv("GEMINI_API_KEY", "")]
    raw += [os.getenv(f"GEMINI_API_KEY_{i}", "") for i in range(1, MAX_KEYS + 1)]
    raw += re.split(r"[\s,;]+", os.getenv("GEMINI_API_KEYS", ""))
    raw += list(saved)
    out: List[str] = []
    for k in raw:
        k = (k or "").strip().strip('"').strip("'")
        if k and k not in out and not k.lower().startswith("your_"):
            out.append(k)
    return out[:MAX_KEYS]


def key_id(key: str) -> str:
    """A short, one-way name for a key, safe to write in a log or a file."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def load_quota(path: Optional[Path] = None) -> Dict[str, float]:
    """Spent (model, key) pairs still waiting for their reset: {"model@keyid": reset time (epoch seconds)}."""
    try:
        data = json.loads(Path(path or QUOTA_FILE).read_text(encoding="utf-8"))
        now = time.time()
        return {str(m): float(t) for m, t in data.items() if "@" in str(m) and float(t) > now}
    except Exception:
        return {}


def save_quota(note: str, until: float, path: Optional[Path] = None) -> None:
    p = Path(path or QUOTA_FILE)
    try:
        cur = load_quota(p)
        cur[note] = float(until)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not save the quota note: %s", exc)


def quota_reset_time(err: str, now: Optional[float] = None) -> float:
    """When a daily-quota refusal says to retry ('retryDelay': '4355s' / 'Please retry in 4355.2s'); else in an hour."""
    m = re.search(r"retry(?:delay)?['\"]?\s*:?\s*(?:in\s*)?['\"]?(\d+(?:\.\d+)?)s", err, re.I)
    return (now if now is not None else time.time()) + (float(m.group(1)) if m else 3600.0)


def is_daily_quota(err: str) -> bool:
    e = err.lower()
    return any(k in e for k in ("per day", "perday", "generaterequestsperday"))


class KeyRing:
    """The keys, a client per key (made when first needed), and which (model, key) pairs are spent for today."""

    def __init__(self, keys: Iterable[str], http_options: Optional[dict] = None) -> None:
        self.keys: List[str] = []
        for k in keys:
            k = (k or "").strip()
            if k and k not in self.keys:
                self.keys.append(k)
        self.keys = self.keys[:MAX_KEYS]
        self.ids = [key_id(k) for k in self.keys]
        self.http_options = http_options or {"api_version": "v1beta", "timeout": 25000}
        self._clients: Dict[int, object] = {}

    def __len__(self) -> int:
        return len(self.keys)

    @staticmethod
    def slot(model: str, i: int) -> str:
        """In-memory name of a (model, key) pair: the bare model for the first key, so one key behaves as before."""
        return model if i == 0 else f"{model}#{i + 1}"

    @staticmethod
    def parse_slot(slot: str) -> Tuple[str, int]:
        if "#" in slot:
            model, n = slot.rsplit("#", 1)
            if n.isdigit():
                return model, int(n) - 1
        return slot, 0

    def note(self, model: str, i: int) -> str:
        return f"{model}@{self.ids[i]}" if 0 <= i < len(self.ids) else f"{model}@?"

    def label(self, model: str, i: int) -> str:
        return model if len(self.keys) <= 1 else f"{model} (key {i + 1})"

    def usable(self, model: str, spent: Dict[str, float]) -> List[int]:
        """Keys whose daily quota for `model` is not spent, in order (key 0 alone when there are no keys at all)."""
        if not self.keys:
            return [0]
        now = time.time()
        return [i for i in range(len(self.keys)) if spent.get(self.note(model, i), 0.0) <= now]

    def client(self, i: int, make=None):
        """The genai client for key i (made once)."""
        if i not in self._clients:
            if make is None:
                from google import genai

                make = lambda key: genai.Client(api_key=key, http_options=self.http_options)  # noqa: E731
            self._clients[i] = make(self.keys[i])
        return self._clients[i]
