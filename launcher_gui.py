"""The app's front door. With no option it opens the window. The packaged app has no python.exe, so it also starts
itself for the other jobs: --run-agent (the dog), --run-script FILE (a script he wrote), --self-test (after a build)."""

from __future__ import annotations

import sys


def _steady_output() -> None:
    """The window reads the agent's output line by line, in UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass


def _run_agent(args: list[str]) -> None:
    import asyncio
    import threading

    from app_paths import enter_data_dir, tidy_logs

    threading.Thread(target=tidy_logs, args=(enter_data_dir(),), daemon=True).start()
    sys.argv = [sys.argv[0], *args]
    import main as agent

    try:
        asyncio.run(agent._async_main())
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001 - goes to the window's log
        import traceback

        traceback.print_exc()
        sys.exit(1)


def _run_script(path: str) -> None:
    """Like `python FILE`: a script that fails says why on stderr and ends with 1. Nobody may get an error box for it."""
    import runpy
    import traceback

    sys.argv = [path]
    try:
        runpy.run_path(path, run_name="__main__")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)


def _open_window() -> None:
    try:
        from app_paths import enter_data_dir
        from doggo_window import main as window

        enter_data_dir()
        window()
    except Exception:  # noqa: BLE001
        import traceback

        if sys.platform != "win32" or not getattr(sys, "frozen", False):
            raise
        import ctypes

        words = traceback.format_exc().strip().splitlines()[-1]
        ctypes.windll.user32.MessageBoxW(None, f"Doggo can't start.\n\n{words[:300]}\n\nInstalling him again usually helps.", "Doggo", 0x10)
        sys.exit(1)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--run-script" and len(args) > 1:
        _steady_output()
        _run_script(args[1])
    elif args and args[0] == "--run-agent":
        _steady_output()
        _run_agent(args[1:])
    elif args and args[0] == "--self-test":
        _steady_output()
        from app_check import main as check

        sys.exit(check())
    else:
        _open_window()


if __name__ == "__main__":
    main()
