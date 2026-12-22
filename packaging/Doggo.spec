# -*- mode: python ; coding: utf-8 -*-
"""What goes into the Windows app. Use packaging/build_app.py, which also checks the result."""

import sys
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules
from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo)

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from app_check import MODULES  # noqa: E402
from app_paths import APP_NAME, VERSION  # noqa: E402

# Only what is named here: never .env, keys.dat, memory/ or logs/.
datas = [(str(ROOT / "assets" / "doggo_icon.ico"), "assets"), (str(ROOT / "chrome_extension"), "chrome_extension"),
         (str(ROOT / "mcp_servers.example.json"), "."), (str(ROOT / "LICENSE"), "."), (str(ROOT / "THIRD_PARTY_NOTICES.md"), ".")]
datas += [(str(p), "assets/dog_avatar") for p in (ROOT / "assets" / "dog_avatar").glob("*.png") if "sheet" not in p.name]
datas += collect_data_files("customtkinter") + collect_data_files("rapidocr_onnxruntime") + collect_data_files("tzdata")

# The dog writes small Python scripts, and there is no Python on the person's PC: bring the whole standard library.
NOT_FOR_SCRIPTS = {"antigravity", "this", "idlelib", "lib2to3", "turtledemo", "turtle", "ensurepip", "test", "venv", "pydoc_data"}
LIB, standard = Path(sys.base_prefix) / "Lib", []
for name in sorted(sys.stdlib_module_names - NOT_FOR_SCRIPTS):
    if (LIB / name).is_dir():
        for file in (LIB / name).rglob("*.py"):
            parts = file.relative_to(LIB).with_suffix("").parts
            if not {"test", "tests", "idle_test", "__main__"} & set(parts):
                standard.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    elif not name.startswith("_") and ((LIB / f"{name}.py").exists() or name in sys.builtin_module_names or (LIB.parent / "DLLs" / f"{name}.pyd").exists()):
        standard.append(name)

hidden = [*MODULES, *standard, "openpyxl", "comtypes.stream", "win32timezone"]
hidden += collect_submodules("google.genai", filter=lambda name: ".tests" not in name) + collect_submodules("websockets")
hidden += [f"numpy._core.{p.stem}" for p in (Path(find_spec("numpy").origin).parent / "_core").glob("*.py") if p.stem != "__init__"]  # one of them is only named in C

a = Analysis(
    [str(ROOT / "launcher_gui.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hidden,
    # Installed on a developer's PC, but not used by the app.
    excludes=["mouseinfo", "pymsgbox",  # GPL; pyautogui does without them
              "tornado", "trio", "werkzeug", "rich", "pygments", "markdown_it", "bs4", "lxml", "watchdog", "bcrypt", "dns", "email_validator", "setuptools",
              "pkg_resources", "_pytest", "pluggy", "google.generativeai", "google.ai", "google.api_core", "zstandard", "brotli", "h2",
              "torch", "torchvision", "transformers", "tensorflow", "scipy", "pandas", "matplotlib", "sklearn", "pytest", "pyarrow", "sympy", "gradio",
              "streamlit", "IPython", "notebook", "jinja2", "exam", "exam_tasks", "sim_exam", "practice", "task_factory", "run_tests"],
    noarchive=False,
)
a.binaries = [b for b in a.binaries if "opencv_videoio_ffmpeg" not in b[0]]  # 54 MB for films; he only looks at pictures

numbers = tuple(int(n) for n in VERSION.split(".")) + (0,)
about = VSVersionInfo(
    ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
    kids=[StringFileInfo([StringTable("040904B0", [
        StringStruct("FileDescription", APP_NAME), StringStruct("ProductName", APP_NAME), StringStruct("FileVersion", VERSION),
        StringStruct("ProductVersion", VERSION), StringStruct("OriginalFilename", f"{APP_NAME}.exe")])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])],
)
exe = EXE(PYZ(a.pure), a.scripts, [("X utf8", None, "OPTION")], exclude_binaries=True, name=APP_NAME, icon=str(ROOT / "assets" / "doggo_icon.ico"),
          version=about, console=False, disable_windowed_traceback=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name=APP_NAME)
