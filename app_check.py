"""Is this build complete? `Doggo.exe --self-test` (or launcher_gui.py --self-test) tries every part that a packaged app
can lose: modules, pictures, the text reader, scripts, key storage, the screen. Nothing is sent, clicked or typed."""

from __future__ import annotations

import importlib
import tempfile
import time
from pathlib import Path
from typing import Callable, List

MODULES = """main approvals live_agent decision2_driver plan_program program_loop program_runner program_skills success_judge app_map explore predictor
safety_gate goal_contract user_intent dog_body dog_commands avatar_overlay screen_hud human_guard browser_dom office_com paint_draw
minecraft_skills control_kernel horizon_kernel general_critic spatiotemporal cognitive_priors omniparser_bridge visual_grounder local_ocr
route_memory run_skills run_outcomes surface_context tab_guard app_guides mcp_client mcp_server workflow_recorder system2_learner
streaming_planner instant_commands interface_mapper skill_synthesizer episodic_memory programmatic_tools doggo_window doggo_welcome
key_store google.genai pywinauto comtypes.client win32com.client sounddevice keyboard mss PIL.ImageTk numpy cv2 onnxruntime
rapidocr_onnxruntime openpyxl psutil httpx websockets pydantic""".split()


def _modules() -> str:
    lost = []
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            lost.append(f"{name} ({type(exc).__name__}: {str(exc)[:80]})")
    if lost:
        raise RuntimeError("missing: " + "; ".join(lost))
    return f"{len(MODULES)} loaded"


def _pictures() -> str:
    from app_paths import code_dir
    from dog_body import STATE_TO_SPRITE

    folder = code_dir() / "assets"
    names = set(STATE_TO_SPRITE.values())
    lost = [n for n in names if not (folder / "dog_avatar" / (n if n.endswith(".png") else f"{n}.png")).exists()]
    lost += [n for n in ("assets/doggo_icon.ico", "chrome_extension/manifest.json") if not (code_dir() / n).exists()]
    if lost:
        raise RuntimeError("missing: " + ", ".join(lost))
    return f"{len(names)} pictures"


def _reader() -> str:
    import io

    from PIL import Image, ImageDraw, ImageFont

    from local_ocr import LocalOCRGrounder

    image = Image.new("RGB", (520, 90), "white")
    ImageDraw.Draw(image).text((20, 20), "Hello Doggo 42", fill="black", font=ImageFont.truetype("arial.ttf", 40))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=95)
    found = " ".join(box.text for box in LocalOCRGrounder().extract_boxes(data.getvalue()))
    if "42" not in found:
        raise RuntimeError(f"read {found!r}")
    return "reads text in pictures"


def _script() -> str:
    from programmatic_tools import run_python_script

    ok, words = run_python_script("import openpyxl, sqlite3, csv\nb = openpyxl.Workbook(); b.active['A1'] = 'é'\nprint('script', b.active['A1'].value, __name__)", 40)
    if not ok or "script é __main__" not in words:
        raise RuntimeError(words[:300])
    with tempfile.TemporaryDirectory() as folder:
        code = f"open(r'{folder}\\in.txt', 'w').write('x')\nopen(r'{Path(folder).parent}\\doggo_outside.txt', 'w').write('x')"
        ok, words = run_python_script(code, 40, write_root=folder)
        if ok or "outside the allowed folder" not in words or not Path(folder, "in.txt").exists():
            raise RuntimeError(f"the folder limit does not hold: {words[:200]}")
    return "runs, and stays in its folder"


def _keys() -> str:
    import key_store

    with tempfile.TemporaryDirectory() as folder:
        path, key = Path(folder) / "keys.dat", "test-key-that-is-not-real-0000"
        key_store.save_keys([key], path)
        if key_store.load_keys(path) != [key] or key in path.read_text():
            raise RuntimeError("keys are not stored safely")
    return "stored encrypted"


def _gemini() -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key="not-a-real-key-0000000000000", http_options={"api_version": "v1beta"})  # nothing is sent
    types.LiveConnectConfig(response_modalities=["AUDIO"])
    return "ready" if client.aio.live and client.models else "?"


def _screen() -> str:
    from win_bridge import WindowsBridge

    bridge = WindowsBridge(dry_run=True)
    try:
        picture, _ = bridge.capture_snapshot()
        if picture.width < 200 or len(picture.som_jpeg_bytes) < 2000:
            raise RuntimeError("no picture of the screen")
        return f"{picture.width}x{picture.height}, {len(picture.elements)} controls"
    finally:
        bridge.close()


def _where() -> str:
    from app_paths import data_dir, is_installed

    return f"{'installed app' if is_installed() else 'from source'}, data in {data_dir()}"


CHECKS: List[tuple[str, Callable[[], str]]] = [
    ("Modules", _modules), ("Pictures", _pictures), ("Text reader", _reader), ("Scripts", _script), ("Keys", _keys), ("Gemini", _gemini), ("Screen", _screen), ("Place", _where),
]


def main() -> int:
    failed = 0
    for name, check in CHECKS:
        start = time.perf_counter()
        try:
            words, mark = check(), "OK  "
        except Exception as exc:  # noqa: BLE001
            words, mark = f"{type(exc).__name__}: {exc}", "FAIL"
            failed += 1
        print(f"[{mark}] {name:12s} {words}  ({time.perf_counter() - start:.1f} s)")
    print("Everything works." if not failed else f"{failed} part(s) do not work.")
    return 1 if failed else 0
