"""Build the Windows app and its installer:  python packaging/build_app.py

It packs the app, collects the licences, searches the result for keys and personal data, starts the packed app's own
check, and makes the installer. Any problem ends it before there is an installer.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.metadata as metadata
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app_paths import APP_NAME, VERSION  # noqa: E402

KEY_SHAPES = re.compile(rb"AIza[0-9A-Za-z_\-]{35}|nvapi-[0-9A-Za-z_\-]{40,}|sk-or-v1-[0-9a-f]{40,}|gh[pousr]_[0-9A-Za-z]{36}|"
                        rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----\s+[A-Za-z0-9+/]{40}")
PRIVATE_NAMES = {".env", "keys.dat", "launcher_settings.json", "mcp_servers.json", "model_quota.json"}
PRIVATE_FOLDERS = {"memory", "logs", "backups", "bench_run", "overnight_pictures", "models"}


def secrets_of(env_file: Path) -> List[bytes]:
    """The builder's own keys, only to make sure that none of them is in the app. They are never shown."""
    from dotenv import dotenv_values

    values = dotenv_values(env_file) if env_file.exists() else {}
    return [part.encode() for name, value in values.items() if value and re.search("KEY|TOKEN|SECRET", name)
            for part in re.split(r"[\s,;]+", value) if len(part) >= 16 and not part.startswith("your_")]


def private_parts(name: str, data: bytes, secrets: Iterable[bytes]) -> List[str]:
    """What in this file must not leave the PC."""
    found = []
    if KEY_SHAPES.search(data):
        found.append("something shaped like a key")
    if any(s in data or s.decode().encode("utf-16-le") in data for s in secrets):
        found.append("one of your own keys")
    person = getpass.getuser().encode()
    low = data.lower()
    for path in (rb"users\%s" % person, rb"users\\%s" % person, rb"users/%s" % person):
        if path.lower() in low or path.decode().encode("utf-16-le").lower() in low:
            found.append("the path of your own folder")
            break
    return [f"{name}: {what}" for what in found]


def search(folder: Path, secrets: List[bytes]) -> Tuple[int, List[str]]:
    """Look into every file, and into the modules packed inside the exe."""
    problems: List[str] = []
    files = [p for p in folder.rglob("*") if p.is_file()]
    for p in files:
        inside = p.relative_to(folder)
        ours = [part.lower() for part in inside.parts if part != "_internal"]
        if p.name.lower() in PRIVATE_NAMES or p.suffix in (".db", ".sqlite") or (len(ours) > 1 and ours[0] in PRIVATE_FOLDERS):
            problems.append(f"{inside}: a private file")

    def look(p: Path) -> List[str]:
        return private_parts(str(p.relative_to(folder)), p.read_bytes(), secrets)

    with ThreadPoolExecutor(4) as pool:
        for found in pool.map(look, files):
            problems += found

    import marshal

    from PyInstaller.archive.readers import CArchiveReader

    count = len(files)
    archive = CArchiveReader(str(folder / f"{APP_NAME}.exe"))
    for name in archive.toc:
        if name.lower().endswith(".pyz"):
            modules = archive.open_embedded_archive(name)
            for module in modules.toc:
                code = modules.extract(module)
                if code is not None:
                    count += 1
                    problems += private_parts(f"module {module}", marshal.dumps(code), secrets)
    return count, problems


def packed_modules(folder: Path) -> Set[str]:
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(folder / f"{APP_NAME}.exe"))
    names = {m.split(".")[0] for n in archive.toc if n.lower().endswith(".pyz") for m in archive.open_embedded_archive(n).toc}
    return names | {re.split(r"[.]", p.name)[0] for p in (folder / "_internal").iterdir()}


def collect_licences(folder: Path) -> Tuple[int, List[str]]:
    """The licence of every package in the app, next to it. Returns how many, and the ones that need a decision."""
    out = folder / "licenses"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    modules, strict, done = packed_modules(folder), [], set()
    for module, owners in metadata.packages_distributions().items():
        if module not in modules:
            continue
        for owner in owners:
            if owner in done:
                continue
            done.add(owner)
            d = metadata.distribution(owner)
            about = d.metadata.get("License-Expression") or "; ".join(c.split("::")[-1].strip() for c in d.metadata.get_all("Classifier") or [] if c.startswith("License"))
            about = about or (d.metadata.get("License") or "see the project page").splitlines()[0]
            texts = [d.locate_file(f) for f in d.files or [] if re.match(r"(licen[sc]e|copying|notice)", Path(str(f)).name, re.I)]
            words = f"{owner} {d.version}\n{about}\n{d.metadata.get('Home-page') or ''}\n\n"
            words += "\n\n".join(Path(str(t)).read_text(encoding="utf-8", errors="replace") for t in texts if Path(str(t)).is_file())
            (out / f"{owner}.txt").write_text(words, encoding="utf-8")
            if re.search(r"(?<!L)(?<!Lesser )(A?GPL|General Public License)", about) and not re.search("LGPL|Lesser", about):
                strict.append(f"{owner} ({about})")
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.exists():
        shutil.copy(python, out / "Python.txt")
    return len(done), strict


def installer_tool() -> str:
    for base in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", ""), os.environ.get("LOCALAPPDATA", "") + r"\Programs"):
        tool = Path(base) / "Inno Setup 6" / "ISCC.exe"
        if tool.exists():
            return str(tool)
    return shutil.which("iscc") or ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Windows app and its installer.")
    parser.add_argument("--out", type=Path, default=ROOT / "release", help="where the app and the installer go")
    parser.add_argument("--env", type=Path, default=ROOT / ".env", help="your .env file, to make sure none of its keys is in the app")
    parser.add_argument("--no-pack", action="store_true", help="check and make the installer from what was packed before")
    parser.add_argument("--no-installer", action="store_true")
    args = parser.parse_args()
    start, app = time.monotonic(), args.out / APP_NAME

    def say(words: str) -> None:
        print(f"[{time.monotonic() - start:5.0f} s] {words}", flush=True)

    if not args.no_pack:
        say("Packing the app...")
        done = subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN", "--distpath", str(args.out),
                               "--workpath", str(args.out / "work"), str(ROOT / "packaging" / "Doggo.spec")], cwd=ROOT)
        if done.returncode:
            return done.returncode
    count, strict = collect_licences(app)
    say(f"Licences of {count} packages are next to the app.")
    if strict:
        say("These are under a strict licence and must not be in the app: " + ", ".join(strict))
        return 1

    secrets = secrets_of(args.env)
    count, problems = search(app, secrets)
    if problems:
        say("Private data in the app:\n  " + "\n  ".join(problems[:40]))
        return 1
    say(f"{count} files and modules searched, also for your {len(secrets)} own keys: nothing private.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "GEMINI"))}
        check = subprocess.run([str(app / f"{APP_NAME}.exe"), "--self-test"], env={**env, "DOGGO_DATA_DIR": folder}, cwd=folder,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    print(check.stdout + check.stderr[-1500:])
    if check.returncode:
        say("The packed app does not work.")
        return 1
    if args.no_installer:
        return 0
    tool = installer_tool()
    if not tool:
        say("Inno Setup 6 is missing, so there is no installer: https://jrsoftware.org/isdl.php")
        return 1
    say("Making the installer...")
    done = subprocess.run([tool, "/Qp", f"/DAppVersion={VERSION}", f"/DSource={app}", f"/DOut={args.out}", str(ROOT / "packaging" / "Doggo.iss")])
    if done.returncode:
        return done.returncode
    setup = args.out / f"{APP_NAME}-Setup-{VERSION}.exe"
    say(f"{setup.name}: {setup.stat().st_size / 1e6:.0f} MB, SHA-256 {hashlib.sha256(setup.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
