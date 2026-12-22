"""Unified surface classification, grounding strategy, and verification policy.

Classifies any Windows foreground snapshot into an explicit surface profile so capture,
grounding, input, local-change verification, and prompt hints adapt cleanly to:
  - browser_dom      : standard web pages with live DOM elements
  - browser_canvas   : web canvas, map, drawing, 3D, or board-game apps in a browser
  - desktop_canvas   : native creative, CAD, design, media, or game windows
  - desktop_uia      : native Win32/WPF/UWP/Electron apps with accessibility trees
  - desktop_shell    : Windows desktop, taskbar, Start menu, or system shell
  - terminal_cli     : PowerShell, cmd, Windows Terminal, WSL, bash consoles
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

BROWSER_CANVAS_HINTS = (
    "openguessr",
    "geoguessr",
    "kleki",
    "jspaint",
    "sketchpad",
    "excalidraw",
    "figma",
    "canva",
    "photopea",
    "pixlr",
    "miro",
    "tldraw",
    "2048",
    "minecraft",
    "tetris",
    "snake",
    "chess.com",
    "lichess",
    "play chess",
    "google maps",
    "maps.google",
    "openstreetmap",
    "street view",
    "blender",
    "scratch",
    "slither",
    "agar.io",
    "krunker",
    "poki",
    "crazygames",
    "coolmath",
    "codepen",
    "three.js",
)

DESKTOP_CANVAS_HINTS = (
    "paint",
    "mspaint",
    "photoshop",
    "gimp",
    "krita",
    "inkscape",
    "blender",
    "illustrator",
    "premiere",
    "after effects",
    "davinci resolve",
    "capcut",
    "clip studio",
    "aseprite",
    "unity",
    "unreal",
    "godot",
    "autocad",
    "fusion 360",
    "solidworks",
    "obs studio",
)

TERMINAL_HINTS = (
    "powershell",
    "windows terminal",
    "command prompt",
    "cmd.exe",
    "git bash",
    "ubuntu",
    "wsl",
    "bash",
    "zsh",
    "mintty",
    "conemu",
    "cmder",
    "wezterm",
    "alacritty",
)

SHELL_HINTS = (
    "program manager",
    "desktop",
    "taskbar",
    "start menu",
    "windows shell experience",
    "searchhost",
)

MAP_HINTS = ("openguessr", "geoguessr", "google maps", "maps.google", "openstreetmap", "street view")
BOARD_GAME_HINTS = ("chess", "lichess", "2048", "tetris", "checkers", "sudoku", "solitaire", "minesweeper")
REALTIME_3D_HINTS = ("minecraft", "krunker", "roblox", "fortnite", "blender", "unity", "unreal", "godot")
DRAWING_HINTS = ("paint", "mspaint", "kleki", "jspaint", "sketchpad", "excalidraw", "krita", "gimp", "photoshop", "photopea", "tldraw", "aseprite")
DOCUMENT_HINTS = ("google docs", "word", "notion", "obsidian", "libreoffice", "wps", "notepad", "visual studio code", "vscode", "cursor")


@dataclass(frozen=True)
class SurfaceContext:
    """Contextual understanding of the active Windows surface."""

    surface_kind: str = "desktop_uia"  # browser_dom | browser_canvas | desktop_canvas | desktop_uia | desktop_shell | terminal_cli
    grounding_strategy: str = "uia_first"  # dom_first | uia_first | hybrid_visual | visual_precision
    is_canvas_or_map: bool = False
    is_map: bool = False
    is_drawing_app: bool = False
    is_board_game: bool = False
    is_realtime_3d: bool = False
    is_document: bool = False
    has_dom: bool = False
    has_uia: bool = False
    uia_density: float = 0.0  # UIA elements per 100k monitor pixels
    verify_roi_radius_px: int = 44
    stage2_crop_px: int = 300
    stage2_out_px: int = 720
    settle_timeout_sec: float = 0.35
    skip_uia_on_fast_action: bool = False
    prompt_hint: str = ""

    def legacy_profile(self) -> str:
        """Map back to legacy 3-way profile names for compatibility."""
        if self.surface_kind in {"browser_canvas", "desktop_canvas"}:
            return "canvas_game"
        if self.surface_kind == "browser_dom":
            return "browser_dom"
        return "desktop_uia"


def _contains_any(text: str, hints: Tuple[str, ...]) -> bool:
    return any(h in text for h in hints)


def classify_surface(
    window_title: str = "",
    process_name: str = "",
    browser_url: str = "",
    uia_count: int = 0,
    dom_count: int = 0,
    width: int = 1920,
    height: int = 1080,
) -> SurfaceContext:
    """Classify the active surface and determine optimal grounding & verification policies."""
    title_low = (window_title or "").strip().lower()
    proc_low = (process_name or "").strip().lower()
    url_low = (browser_url or "").strip().lower()
    combined = f"{title_low} {proc_low} {url_low}".strip()

    is_browser = any(
        b in title_low or b in proc_low
        for b in ("chrome", "edge", "brave", "firefox", "chromium", "opera", "vivaldi")
    )
    has_dom = dom_count > 0
    has_uia = uia_count > 0
    area_100k = max(0.5, (max(1, width) * max(1, height)) / 100000.0)
    uia_density = round(uia_count / area_100k, 2)

    is_map = _contains_any(combined, MAP_HINTS)
    is_drawing = _contains_any(combined, DRAWING_HINTS)
    is_board = _contains_any(combined, BOARD_GAME_HINTS)
    is_3d = _contains_any(combined, REALTIME_3D_HINTS)
    is_doc = _contains_any(combined, DOCUMENT_HINTS)

    # 1. Terminal / CLI
    if not is_browser and _contains_any(combined, TERMINAL_HINTS):
        return SurfaceContext(
            surface_kind="terminal_cli",
            grounding_strategy="uia_first",
            has_dom=False,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=56,
            stage2_crop_px=340,
            stage2_out_px=720,
            settle_timeout_sec=0.35,
            prompt_hint="Terminal surface: prefer run_shell_command when possible, or type_text with press_enter=true.",
        )

    # 2. Desktop / Shell
    if title_low in SHELL_HINTS or (not title_low and not has_dom):
        return SurfaceContext(
            surface_kind="desktop_shell",
            grounding_strategy="uia_first" if has_uia else "visual_precision",
            has_dom=has_dom,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=48,
            stage2_crop_px=280,
            stage2_out_px=720,
            settle_timeout_sec=0.45,
            prompt_hint="Desktop/shell surface: use launch_app/focus_window or click exact taskbar/icon UIA labels.",
        )

    # 3. Browser Canvas / Map / Game
    if is_browser and (_contains_any(combined, BROWSER_CANVAS_HINTS) or is_map or is_board or is_3d):
        if is_map:
            hint = (
                "Interactive map/street-view surface: hover to expand mini-map before clicking inside it; "
                "use exact DOM/visual buttons for Submit/Guess; verify pin location before confirming."
            )
            roi = 64
            crop = 340
        elif is_drawing:
            hint = (
                "Web canvas drawing surface: select tool/color via exact button first and verify highlight; "
                "then drag/click inside the canvas area (0..1000 coordinates)."
            )
            roi = 60
            crop = 300
        elif is_board:
            hint = (
                "Board/puzzle game surface: click inside the game board once to focus keyboard; "
                "use single-key arrows for 2048 or exact square/piece clicks/drags for chess."
            )
            roi = 68
            crop = 320
        elif is_3d:
            hint = (
                "Real-time 3D web game: unpause/click canvas center to capture input; "
                "consider start_autonomous_mode(mode='realtime_3d') for continuous play."
            )
            roi = 80
            crop = 360
        else:
            hint = "Web canvas surface: use DOM/UIA for surrounding UI controls and precision visual coords for canvas targets."
            roi = 60
            crop = 320

        return SurfaceContext(
            surface_kind="browser_canvas",
            grounding_strategy="hybrid_visual",
            is_canvas_or_map=True,
            is_map=is_map,
            is_drawing_app=is_drawing,
            is_board_game=is_board,
            is_realtime_3d=is_3d,
            has_dom=has_dom,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=roi,
            stage2_crop_px=crop,
            stage2_out_px=720,
            settle_timeout_sec=0.40,
            skip_uia_on_fast_action=True,
            prompt_hint=hint,
        )

    # 4. Native Desktop Canvas / Creative / 3D / Game
    if not is_browser and (_contains_any(combined, DESKTOP_CANVAS_HINTS) or is_drawing or is_3d):
        if is_drawing:
            hint = (
                "Creative canvas app: use exact UIA toolbar labels for tools/shapes/colors "
                "(a tiny highlight change or ALREADY_SELECTED confirms selection); shapes may default to outline-only — "
                "to create a solid filled shape, select the Fill/Bucket tool and click INSIDE the drawn shape with the chosen color!"
            )
            roi = 52
            crop = 260
        else:
            hint = "Native visual/3D app: use UIA labels for toolbars/menus and precision zoomed coords inside the viewport."
            roi = 64
            crop = 300

        return SurfaceContext(
            surface_kind="desktop_canvas",
            grounding_strategy="hybrid_visual" if has_uia else "visual_precision",
            is_canvas_or_map=True,
            is_drawing_app=is_drawing,
            is_realtime_3d=is_3d,
            has_dom=False,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=roi,
            stage2_crop_px=crop,
            stage2_out_px=720,
            settle_timeout_sec=0.38,
            skip_uia_on_fast_action=True,
            prompt_hint=hint,
        )

    # 5. Standard Browser DOM Page
    if is_browser and has_dom:
        return SurfaceContext(
            surface_kind="browser_dom",
            grounding_strategy="dom_first",
            is_document=is_doc,
            has_dom=True,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=48,
            stage2_crop_px=300,
            stage2_out_px=720,
            settle_timeout_sec=0.35,
            prompt_hint="Browser DOM surface: prefer exact [DOM #N] browser_click_dom/browser_type_dom; verify position if duplicate labels exist.",
        )

    # 6. Sparse-UIA Custom / Electron / Game-like desktop window -> visual precision
    if not has_uia or uia_density < 0.35:
        return SurfaceContext(
            surface_kind="desktop_canvas",
            grounding_strategy="visual_precision",
            is_canvas_or_map=True,
            is_document=is_doc,
            has_dom=has_dom,
            has_uia=has_uia,
            uia_density=uia_density,
            verify_roi_radius_px=56,
            stage2_crop_px=280,
            stage2_out_px=720,
            settle_timeout_sec=0.40,
            prompt_hint="Low-accessibility visual surface: rely on labeled 0..1000 rulers + zoomed precision grounding.",
        )

    # 7. Standard Native Desktop UIA App
    return SurfaceContext(
        surface_kind="desktop_uia",
        grounding_strategy="uia_first",
        is_document=is_doc,
        has_dom=has_dom,
        has_uia=has_uia,
        uia_density=uia_density,
        verify_roi_radius_px=42,
        stage2_crop_px=280,
        stage2_out_px=720,
        settle_timeout_sec=0.32,
        prompt_hint="Native UIA surface: click exact numbered [ID] controls; verify local highlight for toggles/selections.",
    )


def should_refine_spatial_label(
    label: str,
    surface: Optional[SurfaceContext],
    target_element_id: Optional[int],
    action_value: str,
) -> bool:
    """Decide whether a click target should go through precision grounding + Stage-2 crop refinement."""
    if target_element_id is not None:
        return False
    if action_value not in {"click", "double_click", "right_click"}:
        return False
    lbl = (label or "").strip().lower()
    if len(lbl) < 2:
        return False

    # Pure blind surface clicks (multilingual: EN/FR/ES) don't need expensive OCR/VLM aiming
    pure_generic = {
        "canvas",
        "game board",
        "board",
        "screen",
        "center",
        "workspace",
        "drawing area",
        "click to dismiss",
        "background",
        "page",
        "zone de dessin",
        "aire de dessin",
        "toile",
        "canevas",
        "lienzo",
        "plateau",
        "grille",
        "carte",
        "écran",
        "ecran",
        "fond",
        "sheet",
        "document area",
        "blank canvas",
        "white canvas",
        "inside rectangle",
        "inside circle",
        "inside oval",
        "center of canvas",
    }
    if lbl in pure_generic:
        return False

    # Inside a map/canvas/drawing app, refine ANY named target (e.g. "France", "e4 square", "Back to game", "Fill bucket")
    if surface is not None and surface.is_canvas_or_map:
        if any(g == lbl for g in ("map", "map location", "world map")):
            return False
        return True

    # On standard UIA/DOM surfaces, refine specific non-UIA targets (skip generic labels)
    generic_contains = ("click to dismiss", "drawing area", "empty space", "blank area")
    return not any(g in lbl for g in generic_contains)
