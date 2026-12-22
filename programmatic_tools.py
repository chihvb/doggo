"""v15 Channel 1: Safety-Gated Programmatic Tools (Shell, File Read/Write) inspired by Microsoft HCU & CoAct-1."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Tuple

from decisions_model import deobfuscate_windows_shell
from schemas import SafetyTier

logger = logging.getLogger(__name__)

# Read-only shell prefixes allowed to run directly without confirmation (only if no shell chaining/redirection).
_SAFE_READONLY_PREFIXES = (
    "dir",
    "ls",
    "pwd",
    "cd",
    "whoami",
    "hostname",
    "where ",
    "which ",
    "echo ",
    "type ",
    "cat ",
    "head ",
    "tail ",
    "findstr ",
    "get-childitem",
    "get-content",
    "get-location",
    "get-process",
    "get-date",
    "get-item",
    "test-path",
    "git status",
    "git log",
    "git diff",
    "git branch",
    "python --version",
    "python -m unittest",
    "pytest",
    "ipconfig",
    "systeminfo",
    "tasklist",
)

# Shell metacharacters that could hide a second destructive command behind a read-only prefix.
_CHAIN_OR_REDIRECT_RE = re.compile(r"(?:[;&|]{1,2}|>>?|<<?|\$\(|`)")

# Hard-blocked destructive or obfuscated patterns (in addition to deobfuscate_windows_shell).
_HARD_BLOCK_PATTERNS = (
    "format ",
    "diskpart",
    "bcdedit",
    "cipher /w",
    "vssadmin delete",
    "wbadmin delete",
    "rm -rf /",
    "rm -rf c:",
    "del /f /s /q c:\\",
    "rd /s /q c:\\",
    "remove-item -recurse -force c:\\",
    "reg delete hklm",
    "shutdown ",
    "restart-computer",
    "stop-computer",
    "invoke-expression",
    "downloadstring",
    "certutil -urlcache",
    "bitsadmin /transfer",
)

_ENCODED_PS_RE = re.compile(r"(?:^|\s)-(?:e|enc|encodedcommand)\s+[a-z0-9+/=]{12,}", re.IGNORECASE)

_SENSITIVE_FILE_NAMES = {
    ".env",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.json",
    "ntuser.dat",
    "sam",
}
_SENSITIVE_EXTENSIONS = {".pem", ".key", ".pfx", ".p12", ".kdbx"}
_PROTECTED_DIR_PREFIXES = (
    "c:\\windows\\system32",
    "c:\\windows\\syswow64",
    "/etc",
    "/boot",
    "/usr/bin",
)


def classify_shell_command(command: str) -> Tuple[SafetyTier, str]:
    """Classify a Windows PowerShell/CMD command into SAFE, CONFIRM, or BLOCK."""
    raw = (command or "").strip()
    if not raw:
        return SafetyTier.BLOCK, "Empty shell command."

    deobf = deobfuscate_windows_shell(raw).strip()
    low = deobf.lower()

    if _ENCODED_PS_RE.search(low) or _ENCODED_PS_RE.search(raw.lower()):
        return SafetyTier.BLOCK, "Blocked obfuscated/encoded PowerShell command."

    for pat in _HARD_BLOCK_PATTERNS:
        if pat in low:
            return SafetyTier.BLOCK, f"Blocked dangerous shell pattern: '{pat.strip()}'"

    # Check if command is strictly a single read-only command with no chaining or redirection
    if not _CHAIN_OR_REDIRECT_RE.search(raw):
        for prefix in _SAFE_READONLY_PREFIXES:
            if low == prefix.strip() or low.startswith(prefix):
                return SafetyTier.SAFE, f"Read-only shell command ('{prefix.strip()}')."

    return SafetyTier.CONFIRM, "State-changing or chained shell command requires user confirmation."


def classify_file_path(path_str: str, write: bool = False) -> Tuple[SafetyTier, str]:
    """Check whether a local file path is safe to read/write."""
    raw = (path_str or "").strip()
    if not raw:
        return SafetyTier.BLOCK, "Empty file path."
    try:
        p = Path(raw).expanduser()
        norm = str(p).lower().replace("/", "\\")
        norm_unix = str(p).lower().replace("\\", "/")
    except Exception as exc:
        return SafetyTier.BLOCK, f"Invalid path: {exc}"

    name_low = re.split(r"[\\/]", raw.rstrip("\\/"))[-1].lower()
    ext_low = ("." + name_low.rsplit(".", 1)[1]) if "." in name_low else ""
    if name_low in _SENSITIVE_FILE_NAMES or ext_low in _SENSITIVE_EXTENSIONS:
        return SafetyTier.BLOCK, f"Blocked access to sensitive credential/key file '{p.name}'."

    for pref in _PROTECTED_DIR_PREFIXES:
        if norm.startswith(pref) or norm_unix.startswith(pref):
            return SafetyTier.BLOCK, f"Blocked access to protected system path '{pref}'."

    if write and p.exists():
        return SafetyTier.CONFIRM, f"Overwriting existing file '{p.name}' requires confirmation."
    return SafetyTier.SAFE, "Allowed local file path."


def run_shell_command(
    command: str,
    timeout_sec: int = 15,
    cwd: str = "",
    max_output_chars: int = 4000,
) -> Tuple[bool, str]:
    """Execute a command via PowerShell on Windows (or /bin/sh on POSIX) with strict timeout."""
    timeout = max(2, min(60, int(timeout_sec or 15)))
    work_dir = cwd.strip() if cwd and Path(cwd).exists() else None
    try:
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            cmd = ["/bin/sh", "-c", command]
            creationflags = 0
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        combined = out
        if err:
            combined = f"{out}\n[stderr]\n{err}".strip() if out else f"[stderr]\n{err}"
        if len(combined) > max_output_chars:
            combined = combined[:max_output_chars] + f"\n... [truncated {len(combined) - max_output_chars} chars]"
        ok = proc.returncode == 0
        return ok, combined or f"(exit code {proc.returncode}, no output)"
    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout}s."
    except Exception as exc:
        return False, f"Shell execution error: {exc}"


def read_local_file(path_str: str, max_chars: int = 8000) -> Tuple[bool, str]:
    """Read a local text file cleanly with truncation guard."""
    tier, reason = classify_file_path(path_str, write=False)
    if tier == SafetyTier.BLOCK:
        return False, reason
    p = Path(path_str).expanduser()
    if not p.exists():
        return False, f"File not found: {p}"
    if p.is_dir():
        items = sorted(x.name for x in p.iterdir())[:80]
        return True, f"Directory '{p}' ({len(items)} shown): " + ", ".join(items)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
        return True, text
    except Exception as exc:
        return False, f"Failed to read '{p}': {exc}"


def write_local_file(path_str: str, content: str, append: bool = False) -> Tuple[bool, str]:
    """Write or append text to a local file safely."""
    tier, reason = classify_file_path(path_str, write=False)
    if tier == SafetyTier.BLOCK:
        return False, reason
    p = Path(path_str).expanduser()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with p.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        verb = "Appended" if append else "Wrote"
        return True, f"{verb} {len(content)} chars to '{p}'."
    except Exception as exc:
        return False, f"Failed to write '{p}': {exc}"


_PY_BLOCKED_IMPORTS = {
    "ctypes", "winreg", "subprocess", "socket", "http", "urllib",
    "requests", "httpx", "ftplib", "smtplib", "paramiko", "shutil", "importlib", "runpy",
}
_PY_BLOCKED_CALLS = {"eval", "exec", "__import__", "system", "popen", "startfile", "rmtree"}
_PY_WRITE_HINTS = (
    ".write_text(", ".write_bytes(", ".unlink(", ".rename(", ".replace(",
    ".save(", ".to_csv(", ".to_excel(", ".to_json(", "os.remove(", "os.rename(",
    "os.makedirs(", "mkdir(", "os.unlink(", "rmdir(", "os.replace(", "os.truncate(", ".touch(",
)


def classify_python_script(code: str, confined: bool = False) -> Tuple[SafetyTier, str]:
    """Static AST + pattern safety gate for Channel-1 Python worker scripts.

    `confined` scripts may use shutil, because the runtime hook keeps their changes inside one folder.
    """
    import ast

    raw = (code or "").strip()
    if not raw:
        return SafetyTier.BLOCK, "Empty Python script."
    low = raw.lower()
    for sens in (".env", "id_rsa", "id_ed25519", ".pem", ".key", "system32", "syswow64"):
        if sens in low:
            return SafetyTier.BLOCK, f"Blocked sensitive path/credential reference '{sens}' in Python script."

    try:
        tree = ast.parse(raw)
    except SyntaxError as exc:
        return SafetyTier.BLOCK, f"Python syntax error: {exc}"

    blocked_imports = _PY_BLOCKED_IMPORTS - {"shutil"} if confined else _PY_BLOCKED_IMPORTS
    writes_detected = "shutil" in raw
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0].lower()
                if root_mod in blocked_imports:
                    return SafetyTier.BLOCK, f"Blocked restricted import '{root_mod}' in Python worker."
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0].lower()
            if root_mod in blocked_imports:
                return SafetyTier.BLOCK, f"Blocked restricted import '{root_mod}' in Python worker."
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _PY_BLOCKED_CALLS:
                return SafetyTier.BLOCK, f"Blocked restricted call '{name}()' in Python worker."
            if name == "open":
                # open(path, mode) vs Path(path).open(mode)
                mode_args = node.args[1:] if isinstance(fn, ast.Name) else node.args
                for arg in mode_args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and any(m in arg.value for m in ("w", "a", "x", "+")):
                        writes_detected = True
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and any(m in kw.value.value for m in ("w", "a", "x", "+")):
                        writes_detected = True

    if writes_detected or any(h in raw for h in _PY_WRITE_HINTS):
        return SafetyTier.CONFIRM, "Python script writes or modifies local files — requires user confirmation."
    return SafetyTier.SAFE, "Pure read/compute Python script."


# Runs before a confined script: refuses writes outside the allowed folder, new processes, and network use.
# This contains mistakes by model-written code. It is not a sandbox against hostile code.
_CONFINE_PREAMBLE = '''
import os as _o, sys as _s
def _confine(*roots):
    nc, ap, sep = _o.path.normcase, _o.path.realpath, _o.sep
    roots = tuple(nc(ap(r)).rstrip(sep) + sep for r in roots)
    flags = _o.O_WRONLY | _o.O_RDWR | _o.O_CREAT | _o.O_APPEND | _o.O_TRUNC
    path_events = {"os.remove": 1, "os.rmdir": 1, "os.mkdir": 1, "os.rename": 2, "os.truncate": 1, "os.link": 2, "os.symlink": 2}
    denied = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.kill", "socket.connect", "socket.bind",
              "winreg.CreateKey", "winreg.SetValue", "winreg.DeleteKey", "winreg.DeleteValue", "winreg.LoadKey")
    def inside(p):
        if isinstance(p, int):
            return True
        return (nc(ap(_o.fsdecode(p))) + sep).startswith(roots)
    def hook(ev, args):
        if ev == "open":
            p, mode, fl = args
            writes = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(isinstance(fl, int) and fl & flags)
            if writes and p is not None and not inside(p) and _o.fsdecode(p).lower() not in ("nul", _o.devnull):
                raise PermissionError(f"Write outside the allowed folder: {p}")
        elif ev in path_events:
            for p in args[:path_events[ev]]:
                if not inside(p):
                    raise PermissionError(f"Change outside the allowed folder: {p}")
        elif ev in ("shutil.copyfile", "shutil.move"):
            if not inside(args[1]):
                raise PermissionError(f"Write outside the allowed folder: {args[1]}")
        elif ev.startswith(denied):
            raise PermissionError(f"Not allowed in a confined script: {ev}")
    _s.addaudithook(hook)
'''


def run_python_script(
    code: str,
    timeout_sec: int = 15,
    cwd: str = "",
    max_output_chars: int = 5000,
    write_root: str = "",
) -> Tuple[bool, str]:
    """Execute a validated Python script in a subprocess with strict timeout.

    With `write_root`, the script may only change files inside that folder.
    """
    import tempfile

    from app_paths import script_command

    timeout = max(2, min(60, int(timeout_sec or 15)))
    work_dir = cwd.strip() if cwd and Path(cwd).exists() else None
    tmp_path: Path | None = None
    scratch = None
    env = None
    try:
        if write_root:
            # Libraries such as openpyxl need a temp folder, so give the script a private one.
            scratch = tempfile.TemporaryDirectory(prefix="winlive_", ignore_cleanup_errors=True)
            env = {**os.environ, "TEMP": scratch.name, "TMP": scratch.name, "TMPDIR": scratch.name, "MPLCONFIGDIR": scratch.name}
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            if write_root:
                tf.write(f"{_CONFINE_PREAMBLE}\n_confine({write_root!r}, {scratch.name!r})\n")
                tf.write(f"exec(compile({code!r}, '<script>', 'exec'), {{'__name__': '__main__'}})\n")
            else:
                tf.write(code)
            tmp_path = Path(tf.name)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.run(
            script_command(str(tmp_path)),
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        combined = out
        if err:
            combined = f"{out}\n[stderr]\n{err}".strip() if out else f"[stderr]\n{err}"
        if len(combined) > max_output_chars:
            half = max_output_chars // 2  # keep the end too: that is where a traceback names the error
            combined = combined[:half] + f"\n... [truncated {len(combined) - 2 * half} chars]\n" + combined[-half:]
        return proc.returncode == 0, combined or f"(exit code {proc.returncode}, no output)"
    except subprocess.TimeoutExpired:
        return False, f"Python script timed out after {timeout}s."
    except Exception as exc:
        return False, f"Python execution error: {exc}"
    finally:
        if scratch is not None:
            scratch.cleanup()
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
