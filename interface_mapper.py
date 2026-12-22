"""v18: On-the-Fly Interface Discovery & Persistent AppControlProfile Store (memory/app_profiles/)."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from schemas import ScreenSnapshot

logger = logging.getLogger(__name__)

# Matches hotkey hints embedded in UI labels/tooltips like "Undo (Ctrl+Z)", "Brush (B)", "Fullscreen [F11]"
_HOTKEY_HINT_RE = re.compile(
    r"[\(\[]\s*((?:(?:ctrl|alt|shift|win)\s*\+\s*)*[a-z0-9f]{1,4}(?:\+|\-)?)\s*[\)\]]",
    re.IGNORECASE,
)

_KIND_HINTS = {
    "3d_pointer_lock": ("minecraft", "fps", "doom", "quake", "counter-strike", "roblox", "krunker", "shell shockers"),
    "3d_viewport_orbit": ("blender", "unity", "unreal", "autocad", "fusion", "three.js", "sketchfab", "google earth"),
    "creative_canvas": ("paint", "kleki", "jspaint", "photoshop", "gimp", "figma", "excalidraw", "inkscape", "krita", "canva"),
    "2d_game": ("2048", "tetris", "snake", "chess", "lichess", "wordle", "geoguessr", "openguessr", "pacman", "mario"),
}


def normalize_app_key(window_title: str, browser_url: str = "") -> str:
    """Derive a clean stable profile key from the browser domain or desktop app name."""
    url = (browser_url or "").strip().lower()
    if url:
        m = re.search(r"https?://(?:www\.)?([^/:?#]+)", url)
        if m:
            return re.sub(r"[^a-z0-9._-]+", "_", m.group(1))[:48]
    title = (window_title or "desktop").strip()
    # Usually Windows titles end with " - App Name" or " — App Name"
    parts = re.split(r"\s+[-—|]\s+", title)
    candidate = parts[-1] if len(parts) >= 2 else title
    if candidate.lower() in {"google chrome", "microsoft edge", "brave"} and len(parts) >= 2:
        candidate = parts[-2]
    key = re.sub(r"[^a-z0-9]+", "_", candidate.lower()).strip("_")
    return (key or "desktop")[:48]


def to_window_relative(
    x_px: int,
    y_px: int,
    win_rect: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """Convert absolute screen pixels into 0..1000 window-relative coordinates (resize/monitor invariant)."""
    l, t, r, b = win_rect
    w = max(1, r - l)
    h = max(1, b - t)
    wx = max(0, min(1000, int(round(((x_px - l) / float(w)) * 1000.0))))
    wy = max(0, min(1000, int(round(((y_px - t) / float(h)) * 1000.0))))
    return wx, wy


def from_window_relative(
    wx: int,
    wy: int,
    win_rect: Tuple[int, int, int, int],
) -> Tuple[int, int]:
    """Convert 0..1000 window-relative coordinates back to live absolute screen pixels."""
    l, t, r, b = win_rect
    w = max(1, r - l)
    h = max(1, b - t)
    px = l + int(round((max(0, min(1000, wx)) / 1000.0) * w))
    py = t + int(round((max(0, min(1000, wy)) / 1000.0) * h))
    return px, py


@dataclass
class AppControlProfile:
    """Learned control map for any desktop app, web tool, or game."""

    app_key: str
    app_kind: str = "desktop_app"  # 3d_pointer_lock | 3d_viewport_orbit | creative_canvas | 2d_game | web_app | desktop_app
    window_sample: str = ""
    discovered_hotkeys: Dict[str, str] = field(default_factory=dict)  # label -> hotkey e.g. "undo": "ctrl+z"
    discovered_tools: Dict[str, List[int]] = field(default_factory=dict)  # label -> [wx, wy] in 0..1000 window-relative
    motion_bindings: Dict[str, str] = field(default_factory=dict)  # e.g. {"move": "wasd", "zoom": "ctrl_scroll", "orbit": "middle_drag"}
    custom_actions: Dict[str, str] = field(default_factory=dict)  # action_id -> description for dynamic Decision 2 packs
    probe_count: int = 0
    updated_at: float = 0.0

    def to_compact_summary(self) -> str:
        hk_sample = ", ".join(f"{k}={v}" for k, v in list(self.discovered_hotkeys.items())[:8])
        mb_sample = ", ".join(f"{k}:{v}" for k, v in self.motion_bindings.items())
        return (
            f"Profile[{self.app_key}] kind={self.app_kind} "
            f"tools={len(self.discovered_tools)} hotkeys=[{hk_sample}] bindings=[{mb_sample}]"
        )


def _default_custom_actions_for_kind(app_kind: str) -> Dict[str, str]:
    if app_kind == "3d_viewport_orbit":
        return {
            "orbit_left": "Middle-mouse drag left to orbit 3D viewport around object.",
            "orbit_right": "Middle-mouse drag right to orbit 3D viewport around object.",
            "pan_view": "Shift + middle-mouse drag to pan the 3D viewport.",
            "zoom_in": "Ctrl+Scroll up to zoom into the target.",
            "zoom_out": "Ctrl+Scroll down to zoom out for wider context.",
            "select_tool": "Click or press shortcut for the needed tool.",
            "idle": "No viewport movement needed right now.",
        }
    if app_kind == "creative_canvas":
        return {
            "draw_stroke": "Drag smoothly across the canvas to draw a stroke or shape.",
            "draw_straight": "Shift+Drag to draw a constrained straight line or square.",
            "zoom_in": "Ctrl+Scroll up to zoom in for fine detail.",
            "zoom_out": "Ctrl+Scroll down to see the full canvas.",
            "undo": "Press Ctrl+Z to undo the last stroke.",
            "pick_tool": "Select a toolbar tool or color swatch.",
            "idle": "Drawing step complete.",
        }
    if app_kind == "2d_game":
        return {
            "move_up": "Press Up / W.",
            "move_down": "Press Down / S.",
            "move_left": "Press Left / A.",
            "move_right": "Press Right / D.",
            "action_space": "Press Space / Enter to act or jump.",
            "click_target": "Click a target tile or button on the board.",
            "idle": "Wait briefly for animation.",
        }
    return {
        "click_primary": "Click the primary target control for the goal.",
        "scroll_down": "Scroll down to reveal more content.",
        "scroll_up": "Scroll up to view earlier content.",
        "zoom_in": "Ctrl+Scroll up to inspect fine details.",
        "press_enter": "Submit or confirm the active input.",
        "idle": "No immediate action needed.",
    }


class InterfaceMapper:
    """Discovers and persists AppControlProfiles passively from UIA/DOM and actively via safe micro-probes."""

    def __init__(self, profiles_dir: str = "memory/app_profiles") -> None:
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, AppControlProfile] = {}

    def _path_for(self, app_key: str) -> Path:
        safe = re.sub(r"[^a-z0-9._-]+", "_", app_key.lower())[:48] or "desktop"
        return self.profiles_dir / f"{safe}.json"

    def load_profile(self, app_key: str) -> Optional[AppControlProfile]:
        if app_key in self._cache:
            return self._cache[app_key]
        p = self._path_for(app_key)
        if not p.exists():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            prof = AppControlProfile(**raw)
            self._cache[app_key] = prof
            return prof
        except Exception as exc:
            logger.debug("Failed loading profile %s: %s", app_key, exc)
            return None

    def save_profile(self, prof: AppControlProfile) -> None:
        prof.updated_at = time.time()
        self._cache[prof.app_key] = prof
        p = self._path_for(prof.app_key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(prof), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def classify_app_kind(self, window_title: str, browser_url: str, has_dom: bool) -> str:
        combined = f"{window_title or ''} {browser_url or ''}".lower()
        for kind, hints in _KIND_HINTS.items():
            if any(h in combined for h in hints):
                return kind
        if has_dom or browser_url:
            return "web_app"
        return "desktop_app"

    def passive_discover(
        self,
        snapshot: ScreenSnapshot,
        win_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> AppControlProfile:
        """Zero-cost passive interface scan (<5ms): extracts embedded hotkeys & window-relative tools."""
        app_key = normalize_app_key(snapshot.window_title, snapshot.browser_url)
        existing = self.load_profile(app_key)
        kind = self.classify_app_kind(snapshot.window_title, snapshot.browser_url, bool(snapshot.dom_elements))

        prof = existing or AppControlProfile(
            app_key=app_key,
            app_kind=kind,
            window_sample=snapshot.window_title[:80],
            custom_actions=_default_custom_actions_for_kind(kind),
        )
        prof.app_kind = kind
        prof.window_sample = snapshot.window_title[:80]
        if not prof.custom_actions:
            prof.custom_actions = _default_custom_actions_for_kind(kind)

        rect = win_rect or (
            snapshot.mon_left,
            snapshot.mon_top,
            snapshot.mon_left + max(1, snapshot.width),
            snapshot.mon_top + max(1, snapshot.height),
        )

        # Extract embedded hotkey hints & window-relative coordinates from UIA elements
        for el in (snapshot.elements or [])[:120]:
            name = (el.name or "").strip()
            if not name or name.startswith("[PASSWORD"):
                continue
            m = _HOTKEY_HINT_RE.search(name)
            if m:
                hk = re.sub(r"\s+", "", m.group(1).lower())
                clean_lbl = _HOTKEY_HINT_RE.sub("", name).strip().lower()[:36]
                if clean_lbl and hk:
                    prof.discovered_hotkeys[clean_lbl] = hk
            if el.control_type in {"Button", "MenuItem", "TabItem", "Edit", "ComboBox"} and len(prof.discovered_tools) < 60:
                cx, cy = el.bbox.center
                wx, wy = to_window_relative(cx, cy, rect)
                lbl_key = name.lower()[:40]
                prof.discovered_tools[lbl_key] = [wx, wy]

        # Extract from live Browser DOM elements too
        for de in (snapshot.dom_elements or [])[:80]:
            name = (de.name or "").strip()
            if not name:
                continue
            m = _HOTKEY_HINT_RE.search(name)
            if m:
                hk = re.sub(r"\s+", "", m.group(1).lower())
                clean_lbl = _HOTKEY_HINT_RE.sub("", name).strip().lower()[:36]
                if clean_lbl and hk:
                    prof.discovered_hotkeys[clean_lbl] = hk

        self.save_profile(prof)
        return prof

    def active_micro_probe(
        self,
        bridge: Any,
        snapshot: ScreenSnapshot,
        win_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[AppControlProfile, List[str]]:
        """Safe, reversible micro-probes to discover live controls on unfamiliar games/canvases."""
        prof = self.passive_discover(snapshot, win_rect=win_rect)
        findings: List[str] = []

        # Only run motion probes on canvas/game/3D apps (never send random keys into email/docs!)
        if prof.app_kind not in {"3d_pointer_lock", "3d_viewport_orbit", "creative_canvas", "2d_game"}:
            findings.append(f"Passive scan sufficient for {prof.app_kind} ({len(prof.discovered_tools)} tools, {len(prof.discovered_hotkeys)} hotkeys).")
            return prof, findings

        # Probe 1: Test whether Scroll changes view (zoom/scroll)
        try:
            ok_s, _ = bridge.execute_modifier_scroll(120, [], snapshot=snapshot)
            if ok_s:
                changed, _ = bridge.wait_for_change(timeout_sec=0.22, min_wait_sec=0.05)
                if changed:
                    prof.motion_bindings["zoom"] = "scroll"
                    findings.append("Scroll wheel affects viewport (zoom/scroll) — reverting.")
                    bridge.execute_modifier_scroll(-120, [], snapshot=snapshot)
        except Exception:
            pass

        # Probe 2: For 2D/3D games, test whether arrow key vs 'w' moves screen
        if prof.app_kind in {"2d_game", "3d_pointer_lock"}:
            for probe_name, keys in (("arrows", ["right"]), ("wasd", ["d"])):
                try:
                    ok_k, _ = bridge.execute_key_sequence(keys, interval_ms=40, snapshot=snapshot)
                    if ok_k:
                        changed, _ = bridge.wait_for_change(timeout_sec=0.22, min_wait_sec=0.05)
                        if changed:
                            prof.motion_bindings["move"] = probe_name
                            findings.append(f"Detected active movement scheme: {probe_name}")
                            # Reversible step back
                            back = ["left"] if probe_name == "arrows" else ["a"]
                            bridge.execute_key_sequence(back, interval_ms=40, snapshot=snapshot)
                            break
                except Exception:
                    pass

        prof.probe_count += 1
        self.save_profile(prof)
        return prof, findings
