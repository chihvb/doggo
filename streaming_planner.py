"""Freefall-inspired Streaming Line-by-Line Vision Planner (`delegate_task` handoff).

Lets gemini-4-live stay ultra-fast for voice & steering while handing complex multi-step tasks
to a dedicated streaming vision planner (`gemini-flash-latest` / `gemini-3.1-flash-lite`) that
emits one command per line and executes each line the moment it arrives — stopping immediately
on large screen changes, NO_EFFECT, human takeover, or Double-Esc.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Callable, List, Optional, Tuple

from schemas import ActionType, LiveObservation, ScreenSnapshot

logger = logging.getLogger(__name__)


def parse_planner_command_line(line: str) -> Optional[Tuple[str, Any]]:
    """Parse one streamed planner command line into (kind, payload).

    Supported grammar (one command per line):
      click_id <id> "<label>"
      click_dom <dom_id> "<label>"
      click_xy <x_norm> <y_norm> "<label>"
      move_xy <x_norm> <y_norm> "<label>"
      type "<text>" [enter]
      type_dom <dom_id> "<text>" [enter]
      press <key1+key2>
      scroll <delta>
      launch "<app_or_url>"
      focus "<window_title>"
      wait <seconds>
      done "<summary>"
    """
    raw = (line or "").strip()
    if not raw or raw.startswith("#") or raw.startswith("```"):
        return None
    # Strip optional leading numbering like "1. " or "- "
    raw = re.sub(r"^(?:\d+[\.\)]\s*|[-*]\s*)", "", raw).strip()

    m = re.match(r'^done(?:\s+["\']?(.*?)["\']?)?$', raw, re.IGNORECASE)
    if m:
        return ("done", (m.group(1) or "Task completed").strip())

    m = re.match(r'^click_dom\s+(\d+)(?:\s+["\']?(.*?)["\']?)?$', raw, re.IGNORECASE)
    if m:
        return ("browser_click_dom", {"dom_id": int(m.group(1)), "label": (m.group(2) or "").strip()})

    m = re.match(r'^type_dom\s+(\d+)\s+["\'](.+?)["\'](\s+enter)?$', raw, re.IGNORECASE)
    if m:
        return (
            "browser_type_dom",
            {"dom_id": int(m.group(1)), "text": m.group(2), "press_enter": bool(m.group(3))},
        )

    m = re.match(r'^click_id\s+(\d+)(?:\s+["\']?(.*?)["\']?)?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner click_id {m.group(1)}",
                suggested_action=ActionType.CLICK,
                candidate_element_ids=[int(m.group(1))],
                target_description=(m.group(2) or "").strip(),
                confidence=0.92,
            ),
        )

    m = re.match(r'^click_xy\s+(\d+)\s+(\d+)(?:\s+["\']?(.*?)["\']?)?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner click_xy ({m.group(1)},{m.group(2)})",
                suggested_action=ActionType.CLICK,
                x_norm=max(0, min(1000, int(m.group(1)))),
                y_norm=max(0, min(1000, int(m.group(2)))),
                target_description=(m.group(3) or "").strip(),
                confidence=0.90,
            ),
        )

    m = re.match(r'^move_xy\s+(\d+)\s+(\d+)(?:\s+["\']?(.*?)["\']?)?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner move_xy ({m.group(1)},{m.group(2)})",
                suggested_action=ActionType.MOVE,
                x_norm=max(0, min(1000, int(m.group(1)))),
                y_norm=max(0, min(1000, int(m.group(2)))),
                target_description=(m.group(3) or "").strip(),
                confidence=0.92,
            ),
        )

    m = re.match(r'^type\s+["\'](.+?)["\'](\s+enter)?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner type {m.group(1)[:30]!r}",
                suggested_action=ActionType.TYPE,
                text_to_type=m.group(1),
                press_enter=bool(m.group(2)),
                confidence=0.92,
            ),
        )

    m = re.match(r'^press\s+([a-z0-9_+\-\s]+)$', raw, re.IGNORECASE)
    if m:
        keys = [k.lower() for k in re.split(r"[+\s]+", m.group(1).strip()) if k]
        if keys:
            return (
                "obs",
                LiveObservation(
                    screen_summary=f"Planner press {'+'.join(keys)}",
                    suggested_action=ActionType.HOTKEY,
                    hotkey=keys,
                    target_description="+".join(keys),
                    confidence=0.92,
                ),
            )

    m = re.match(r'^scroll\s+(-?\d+)$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner scroll {m.group(1)}",
                suggested_action=ActionType.SCROLL,
                scroll_delta=int(m.group(1)),
                confidence=0.92,
            ),
        )

    m = re.match(r'^launch\s+["\']?(.+?)["\']?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner launch {m.group(1)}",
                suggested_action=ActionType.LAUNCH_APP,
                app_or_url=m.group(1).strip(),
                target_description=m.group(1).strip(),
                confidence=0.95,
            ),
        )

    m = re.match(r'^focus\s+["\']?(.+?)["\']?$', raw, re.IGNORECASE)
    if m:
        return (
            "obs",
            LiveObservation(
                screen_summary=f"Planner focus {m.group(1)}",
                suggested_action=ActionType.FOCUS_WINDOW,
                window_title_query=m.group(1).strip(),
                target_description=m.group(1).strip(),
                confidence=0.95,
            ),
        )

    return None


class StreamingTaskPlanner:
    """Streams one-command-per-line vision plans and executes each line immediately with re-observation."""

    def __init__(self, system2: Any) -> None:
        self.system2 = system2

    def _stream_lines_sync(
        self,
        model_name: str,
        jpeg_bytes: bytes,
        prompt: str,
    ) -> List[str]:
        """Stream from Gemini and return complete non-empty lines as fast as they arrive."""
        lines: List[str] = []
        buf = ""
        resp_stream = self.system2._client.models.generate_content_stream(
            model=model_name,
            contents=[
                self.system2._types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=self.system2._types.GenerateContentConfig(temperature=0.15, max_output_tokens=220),
        )
        for chunk in resp_stream:
            txt = getattr(chunk, "text", None) or ""
            if not txt:
                continue
            buf += txt
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.strip():
                    lines.append(line.strip())
        if buf.strip():
            lines.append(buf.strip())
        return lines

    async def plan_next_lines(
        self,
        goal: str,
        snapshot: ScreenSnapshot,
        history_notes: List[str],
        app_notes_block: str = "",
    ) -> List[str]:
        prompt = (
            "You are a fast, surgical Windows desktop planner. Emit ONLY 1 to 3 executable command lines (one per line, NO prose, NO markdown).\n"
            "STOP emitting after any command that will open a new page/modal/window so you can re-observe the updated screen.\n\n"
            "ALLOWED COMMAND GRAMMAR:\n"
            '  click_dom <dom_id> "<label>"      (PREFER when [DOM #N] is listed!)\n'
            '  type_dom <dom_id> "<text>" [enter]\n'
            '  click_id <uia_id> "<label>"       (PREFER when Windows UIA [id] is listed!)\n'
            '  click_xy <x_norm> <y_norm> "<label>"  (0..1000 cyan rulers, only if no DOM/UIA)\n'
            '  move_xy <x_norm> <y_norm> "<label>"\n'
            '  type "<text>" [enter]\n'
            "  press <key1+key2>                 (e.g. press ctrl+a, press up, press enter)\n"
            "  scroll <-450|450>\n"
            '  launch "<app_or_url>"\n'
            '  focus "<window_title>"\n'
            '  done "<short summary>"            (ONLY when visually verified complete!)\n\n'
            f"GOAL: {goal}\n"
            + (f"\n{app_notes_block}\n" if app_notes_block else "")
            + "\nRECENT STEPS:\n"
            + ("\n".join(history_notes[-6:]) if history_notes else "None yet.")
            + "\n\nCURRENT SCREEN:\n"
            + snapshot.compact_element_table()
        )

        for model_name in self.system2._model_chain():
            try:
                lines = await asyncio.wait_for(
                    asyncio.to_thread(self._stream_lines_sync, model_name, snapshot.som_jpeg_bytes, prompt),
                    timeout=10.0,
                )
                if lines:
                    return lines
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self.system2._exhausted_models.add(model_name)
                else:
                    logger.warning("StreamingTaskPlanner (%s) failed: %s", model_name, exc)
        return []
