"""Drop-in WindowsAgentArena & OSWorld 2.0/2.1 benchmark adapter for WinLive v17 (3-model Gemini stack)."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from decision2_client import Decision2Client
from system2_learner import System2Advisor
from visual_grounder import BestOfNVisualGrounder, RollingStateCompactor

logger = logging.getLogger(__name__)


def parse_a11y_candidates(
    a11y_tree: str,
    screen_w: int = 1920,
    screen_h: int = 1080,
    limit: int = 240,
) -> Tuple[Dict[str, str], Dict[str, Tuple[int, int]]]:
    """Parse a WindowsAgentArena/OSWorld XML accessibility tree into (candidates_map, center_xy_map)."""
    candidates: Dict[str, str] = {}
    centers: Dict[str, Tuple[int, int]] = {}
    if not a11y_tree or not a11y_tree.strip().startswith("<"):
        return candidates, centers

    try:
        root = ET.fromstring(a11y_tree)
    except Exception:
        return candidates, centers

    idx = 0
    for elem in root.iter():
        if idx >= limit:
            break
        name = (elem.attrib.get("name") or elem.attrib.get("Name") or elem.text or "").strip()
        if not name:
            continue
        # Parse bounding box from common WAA/OSWorld attributes
        cx, cy = _extract_center(elem.attrib, screen_w, screen_h)
        if cx is None or cy is None:
            continue
        idx += 1
        key = f"el_{idx}"
        tag = elem.tag.split("}")[-1]
        candidates[key] = f"{tag}: {name[:64]} at ({cx},{cy})"
        centers[key] = (cx, cy)
    return candidates, centers


def _extract_center(attrib: Dict[str, str], screen_w: int, screen_h: int) -> Tuple[Optional[int], Optional[int]]:
    # Format 1: BoundingRectangle="left,top,right,bottom" or "(x, y, w, h)"
    for k in ("BoundingRectangle", "bounding_rectangle", "rect"):
        val = attrib.get(k)
        if val:
            nums = [int(float(n)) for n in re.findall(r"-?\d+(?:\.\d+)?", val)]
            if len(nums) >= 4:
                x1, y1, x2, y2 = nums[:4]
                if x2 > x1 and y2 > y1:
                    return max(0, min(screen_w - 1, (x1 + x2) // 2)), max(0, min(screen_h - 1, (y1 + y2) // 2))
    # Format 2: screencoord="(x, y)" + size="(w, h)" (OSWorld AT-SPI)
    coord = attrib.get("screencoord") or attrib.get("{uri:deskat:component.at-spi.gnome.org}screencoord")
    size = attrib.get("size") or attrib.get("{uri:deskat:component.at-spi.gnome.org}size")
    if coord and size:
        c = [int(float(n)) for n in re.findall(r"-?\d+(?:\.\d+)?", coord)]
        s = [int(float(n)) for n in re.findall(r"-?\d+(?:\.\d+)?", size)]
        if len(c) >= 2 and len(s) >= 2 and s[0] > 4 and s[1] > 4:
            return max(0, min(screen_w - 1, c[0] + s[0] // 2)), max(0, min(screen_h - 1, c[1] + s[1] // 2))
    return None, None


class WindowsAgentArenaAdapter:
    """Standard predict(instruction, obs) / reset() benchmark agent powered by Decision 2 + Flash-Lite."""

    def __init__(
        self,
        api_key: str,
        decision2_model: str = "gemini-decision-2",
        system2_model: str = "gemini-3.1-flash-lite",
        screen_w: int = 1920,
        screen_h: int = 1080,
    ) -> None:
        self.api_key = api_key
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.decision2 = Decision2Client(api_key=api_key, model=decision2_model)
        self.system2 = System2Advisor(api_key=api_key, model=system2_model) if api_key else None
        self.grounder = BestOfNVisualGrounder(system2=self.system2, decision2=self.decision2)
        self.compactor = RollingStateCompactor(compact_every=12)
        self.step_count = 0
        self.history: List[str] = []

    def reset(self, runtime_logger: Any = None) -> None:
        self.step_count = 0
        self.history = []
        self.compactor.reset("")

    def predict(self, instruction: str, obs: Dict[str, Any]) -> Tuple[str, List[str]]:
        """Evaluate one benchmark observation and return (rationale, [pyautogui_or_control_action])."""
        if self.step_count == 0:
            self.compactor.reset(instruction)
        self.step_count += 1

        screenshot: bytes = obs.get("screenshot") or b""
        a11y_tree: str = obs.get("accessibility_tree") or ""
        window_title: str = str(obs.get("window_title") or "Desktop")

        candidates, centers = parse_a11y_candidates(a11y_tree, self.screen_w, self.screen_h)
        world_state = {
            "goal": instruction,
            "window": window_title,
            "step": self.step_count,
            "digest": self.compactor.maybe_compact(self.step_count, self.history)
            or self.compactor.state.to_compact_text(),
            "recent": self.history[-5:],
        }

        dec = self.decision2.decide_desktop_tick(
            current_jpeg=screenshot,
            world_state=world_state,
            candidates=candidates,
            resolution="medium",
        )

        if dec.goal_done_prob >= 0.88:
            self.history.append(f"Step {self.step_count}: DONE (P={dec.goal_done_prob:.2f})")
            return f"Goal visually verified complete (P={dec.goal_done_prob:.2f}).", ["DONE"]

        if dec.action_kind == "wait":
            self.history.append(f"Step {self.step_count}: WAIT")
            return "Waiting for UI to finish loading.", ["WAIT"]

        if dec.action_kind in {"scroll_down", "scroll_up"}:
            delta = -500 if dec.action_kind == "scroll_down" else 500
            cmd = f"pyautogui.scroll({delta})"
            self.history.append(f"Step {self.step_count}: {cmd} (ok=True, state_changed=True)")
            return f"Decision2 chose {dec.action_kind}.", [cmd]

        if dec.action_kind == "press_enter":
            cmd = "pyautogui.press('enter')"
            self.history.append(f"Step {self.step_count}: {cmd} (ok=True, state_changed=True)")
            return "Decision2 chose press_enter.", [cmd]

        if dec.action_kind in {"click", "double_click"} and dec.target_key in centers:
            cx, cy = centers[dec.target_key]
            fn = "doubleClick" if dec.action_kind == "double_click" else "click"
            cmd = f"pyautogui.{fn}({cx}, {cy})"
            self.history.append(f"Step {self.step_count}: {fn}({dec.target_key}) at ({cx},{cy}) (ok=True, state_changed=True)")
            return f"Decision2 picked {dec.target_key} (conf={dec.confidence:.2f}, {dec.latency_ms:.0f}ms).", [cmd]

        # Fallback: Best-of-N visual grounding when accessibility tree lacks the target
        if screenshot:
            located = self.grounder.locate_verified_target(
                jpeg_bytes=screenshot,
                target_label=instruction[:80],
                goal=instruction,
                window_title=window_title,
            )
            if located is not None:
                xn, yn, note = located
                cx = int(round((xn / 1000.0) * self.screen_w))
                cy = int(round((yn / 1000.0) * self.screen_h))
                cmd = f"pyautogui.click({cx}, {cy})"
                self.history.append(f"Step {self.step_count}: visual_click({cx},{cy}) [{note}] (ok=True, state_changed=True)")
                return f"Best-of-N visual grounder: {note}", [cmd]

        self.history.append(f"Step {self.step_count}: WAIT (low confidence fallback)")
        return "No high-confidence action found; waiting.", ["WAIT"]
