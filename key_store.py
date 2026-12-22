"""The Gemini keys a person enters in the app.

They are kept in keys.dat in the data folder, encrypted by Windows (DPAPI) for this Windows user: another user, or a
copy of the file on another PC, can't read them. They are never logged, printed, or passed on a command line.
Keys in .env keep working and come first.
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from app_paths import data_dir
from gemini_keys import MAX_KEYS

KEYS_FILE = "keys.dat"
_PURPOSE = b"doggo gemini keys v1"
# The three models the program can't do without: planner, chooser, voice.
NEEDED_MODELS = ("gemini-3.1-flash-lite", "gemini-decision-2", "gemini-4-live")
_API = "https://generativelanguage.googleapis.com/v1beta/models/"


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def _dpapi(call: str, data: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("Keys can only be stored on Windows.")
    def blob(raw: bytes) -> _Blob:
        return _Blob(len(raw), ctypes.cast(ctypes.create_string_buffer(raw, len(raw)), ctypes.POINTER(ctypes.c_char)))

    source, purpose, out = blob(data), blob(_PURPOSE), _Blob()
    no_window = 0x1  # CRYPTPROTECT_UI_FORBIDDEN
    if not getattr(ctypes.windll.crypt32, call)(
        ctypes.byref(source), None, ctypes.byref(purpose), None, None, no_window, ctypes.byref(out)
    ):
        raise OSError(f"Windows could not do {call}.")
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(out.data, ctypes.c_void_p))


def protect(text: str) -> str:
    return base64.b64encode(_dpapi("CryptProtectData", text.encode("utf-8"))).decode("ascii")


def unprotect(text: str) -> str:
    return _dpapi("CryptUnprotectData", base64.b64decode(text)).decode("utf-8")


def clean_key(text: str) -> str:
    """A pasted key without quotes, spaces, or the 'GEMINI_API_KEY=' in front of it."""
    text = re.sub(r"^\s*(?:export\s+)?[A-Z_0-9]+\s*=\s*", "", text or "")
    return re.sub(r"[\s\"'`]+", "", text)


def looks_like_key(text: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.\-]{20,200}", text))


def hint(key: str) -> str:
    """Enough of a key to tell two apart, and no more."""
    return f"…{key[-4:]}" if len(key) >= 20 else "…"


def load_keys(path: Optional[Path] = None) -> List[str]:
    """The saved keys, in order. One that this Windows user can't open is left out."""
    try:
        saved = json.loads(Path(path or data_dir() / KEYS_FILE).read_text(encoding="utf-8")).get("keys", [])
    except (OSError, ValueError, AttributeError):
        return []
    out: List[str] = []
    for one in saved:
        try:
            key = unprotect(one)
        except (OSError, ValueError, TypeError):
            continue
        if key and key not in out:
            out.append(key)
    return out[:MAX_KEYS]


def save_keys(keys: Iterable[str], path: Optional[Path] = None) -> List[str]:
    """Replace the saved keys. Returns what is saved now. Raises OSError when that is not possible."""
    unique: List[str] = []
    for key in map(clean_key, keys):
        if key and key not in unique:
            unique.append(key)
    unique = unique[:MAX_KEYS]
    p = Path(path or data_dir() / KEYS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "keys": [protect(k) for k in unique]}), encoding="utf-8")
    os.replace(tmp, p)
    return unique


@dataclass
class KeyCheck:
    status: str  # ok | wrong | blocked | busy | offline | no_model
    message: str

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "busy")


def _ask_google(key: str, model: str, timeout: float) -> int:
    """HTTP status of a look at one model's description. It costs no quota. The key goes in a header, not in the address."""
    request = urllib.request.Request(_API + model, headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return int(answer.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def check_key(key: str, models: Sequence[str] = NEEDED_MODELS, timeout: float = 8.0,
              ask: Optional[Callable[[str, str, float], int]] = None) -> KeyCheck:
    """Is this key good for the program? The answer is in words a person can act on."""
    key = clean_key(key)
    if not looks_like_key(key):
        return KeyCheck("wrong", "That doesn't look like a Gemini key. Copy the whole key from Google AI Studio and paste it here.")
    missing = []
    for model in models:
        try:
            code = (ask or _ask_google)(key, model, timeout)
        except Exception:  # noqa: BLE001 - no network, a proxy, a certificate
            return KeyCheck("offline", "I can't reach Google right now. Check your internet connection and try again.")
        if code in (400, 401):
            return KeyCheck("wrong", "Google doesn't know this key. Copy it again from Google AI Studio, or make a new one.")
        if code == 403:
            return KeyCheck("blocked", "Google knows this key but doesn't let it use Gemini. Make a new key in Google AI Studio.")
        if code == 429:
            return KeyCheck("busy", "The key is right, but its limit is used up for now. It will work again later.")
        if code == 404:
            missing.append(model)
        elif code >= 500:
            return KeyCheck("offline", "Google has a problem at the moment. Try again in a minute.")
    if missing:
        return KeyCheck("no_model", "The key is right, but it can't use " + " or ".join(missing) + " yet. Try a key from another Google project.")
    return KeyCheck("ok", "Your key works.")
