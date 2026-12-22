"""Phase 1: In-Vitro Cognitive Priors, Regime Classifier, and Seeded Skill Bootstrap.

Encodes universal, domain-agnostic operating competence that an agent cannot efficiently
discover via random runtime trial-and-error:
  - 4 Control Regimes: symbolic | discrete_ui | spatial_canvas | continuous_control
  - Epistemic verification, Pre-Commit Invariant, Active System-ID, Control-Theory
    (PD-damped setpoints + deadman-hover), and Long-Horizon Web/Ops playbooks.
  - Idempotent seeding into EpisodicMemoryStore (SQLite FTS5) & SkillSynthesizer so
    only the 4-6 relevant laws for the active regime are recalled in <2ms.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from episodic_memory import EpisodicMemoryStore
from skill_synthesizer import SkillSynthesizer

REGIME_SYMBOLIC = "symbolic"
REGIME_DISCRETE_UI = "discrete_ui"
REGIME_SPATIAL_CANVAS = "spatial_canvas"
REGIME_CONTINUOUS_CONTROL = "continuous_control"

ALL_REGIMES = (
    REGIME_SYMBOLIC,
    REGIME_DISCRETE_UI,
    REGIME_SPATIAL_CANVAS,
    REGIME_CONTINUOUS_CONTROL,
)

# Concise, high-leverage universal laws grouped by regime (never hardcoded to single apps).
IN_VITRO_PRIORS: Dict[str, List[str]] = {
    "global": [
        "SURFACE PRECONDITION: Never execute in-app input until BOTH foreground window/URL AND visual/DOM state confirm the target surface is loaded (not a menu, splash, loading screen, or chat/IDE window).",
        "CLOSED-LOOP VERIFY: Every action must check post-state (DOM/UIA/pixel/telemetry delta). After 2 zero-effect repeats or 1 A<->B oscillation, FORBID repeating that action and pivot channel or strategy.",
        "CHANNEL PRIORITY: Prefer deterministic Code/API/COM/Shell -> Semantic Browser DOM / Native UIA -> Coarse-to-Fine Visual Grounding -> Continuous Motor Loop.",
        "PRE-COMMIT INVARIANT: Before any irreversible action (Publish, Pay, Delete, Send, Submit, Guess), verify concrete visual/data evidence that the target accurately satisfies the goal. Never fake confidence or joke away failure.",
        "READ BEFORE GUESS: In any unfamiliar app, simulator, or site, inspect visible labels, menus, tooltips, HUD telemetry, or help/controls screens BEFORE probing blind inputs.",
        "SPATIO-TEMPORAL GROUNDING: Use live time (local_time, unchanged_s, after_pause) to distinguish loading from stalls and reason about schedules; use 2D scroll_depth and 3D heading/landmark bearings to stay oriented and avoid dead-end loops.",
    ],
    REGIME_SYMBOLIC: [
        "PREPARE OFFLINE FIRST: For multi-item tasks (catalogs, CSVs, images, reports, configs), generate and validate structured data/assets offline via Python/files before touching fragile GUI forms.",
        "VERIFY ARTIFACTS ON DISK: Confirm generated files exist, are non-empty, parse cleanly, and match required dimensions/schema before referencing or uploading them.",
        "SAFE SANDBOX HYGIENE: Write only inside allowed directories using full paths; never hardcode secrets or invoke destructive system commands without explicit confirmation.",
        "IDEMPOTENT AUTOMATION: Design scripts and API calls so re-running after a partial failure checks existing state instead of creating duplicates.",
    ],
    REGIME_DISCRETE_UI: [
        "CHECKPOINT LONG MISSIONS: Break multi-page workflows (e.g. store setup, onboarding, admin panels) into explicit milestones with a persistent blackboard tracking URLs, IDs, created items, and pending steps.",
        "HUMAN BOUNDARY HANDOFF: Immediately recognize login/2FA, CAPTCHA, credit card/billing, or legal consent walls; save exact mission state to the blackboard, pause cleanly for the user, and resume at the next subtask.",
        "OVERLAY & FORM HYGIENE: Dismiss cookie/promo/modal overlays via Esc or inside-page buttons first (never close the browser window). Prefer DOM batch-fill over repetitive single-field clicks.",
        "END-TO-END AUDIT: After configuring a site, store, form, or document, open the live preview or summary page and verify every deliverable visibly renders as requested.",
    ],
    REGIME_SPATIAL_CANVAS: [
        "CALIBRATE COORDINATES FIRST: Read visible grid/rulers/bounds before clicking; use coarse-to-fine cropped zoom grounding for tiny icons, maps, or dense diagrams.",
        "ANTI-ZOOM PING-PONG: If zooming in/out misses an off-center target, PAN toward the target or pin/act directly while visible rather than toggling zoom at the same center point.",
        "PRECISION & UNDO: For crisp geometric artwork/diagrams, render via Pillow/SVG and paste onto canvas when possible; if a manual stroke misses, immediately undo (Ctrl+Z) before retrying.",
        "HOVER-EXPANDABLE WIDGETS: When a collapsed panel or minimap opens on hover, reset cursor outside and re-hover if a second hover yields 0% visual diff.",
    ],
    REGIME_CONTINUOUS_CONTROL: [
        "ACTIVE SYSTEM IDENTIFICATION: On any unseen dynamical interface (drone, vehicle, 3D world, robot, sim), run bounded reversible micro-probes (10% amplitude, 60-100ms) to learn axis polarity, pointer-lock vs cursor, tap vs hold, and gain BEFORE commanding large moves.",
        "DAMPED SETPOINT CONTROL: Never drive continuous dynamics with open-loop full-throttle bang-bang pulses. Output smooth error-proportional setpoints, decelerate as error shrinks, and stabilize velocity before tight turns or landing/docking.",
        "DEADMAN NEUTRAL FAILSAFE: Immediately return sticks/keys/throttle to neutral/hover whenever frame latency spikes, API rate-limits occur, or target window focus is lost.",
        "STOP-AND-ACT SEPARATION: For precision targeting/interaction in 3D worlds (mining, placing, docking, aiming), arrest translational drift before executing discrete action bursts.",
        "MULTI-STAGE ESCAPE REFLEX: When visual motion or telemetry stalls under non-zero thrust/movement, escalate systematically: probe/clear obstacle -> decisive 120-deg heading change -> reverse + 180-deg re-plan.",
    ],
}

# Domain-agnostic seeded procedural macros for SkillSynthesizer
SEEDED_ACTION_SKILLS: List[Dict[str, object]] = [
    {
        "name": "dismiss_modal_or_overlay",
        "description": "Safely dismiss an in-page popup, cookie banner, or modal dialog without closing the host browser window.",
        "app_key": "global",
        "steps": [
            {"action": "hotkey", "keys": ["escape"]},
            {"action": "wait", "seconds": 0.3},
        ],
    },
    {
        "name": "complete_save_as_dialog",
        "description": "Focus the filename box in a Windows Save As dialog, type {{file_path}}, and press Enter.",
        "app_key": "global",
        "steps": [
            {"action": "hotkey", "keys": ["alt", "n"]},
            {"action": "type", "text": "{{file_path}}", "clear_first": True, "press_enter": True},
            {"action": "wait", "seconds": 0.5},
        ],
    },
    {
        "name": "undo_last_canvas_action",
        "description": "Undo the most recent mistargeted stroke or edit on any canvas or editor.",
        "app_key": "global",
        "steps": [
            {"action": "hotkey", "keys": ["ctrl", "z"]},
            {"action": "wait", "seconds": 0.25},
        ],
    },
    {
        "name": "paste_clipboard_onto_canvas",
        "description": "Paste an image or structured asset from the clipboard onto the active canvas/editor.",
        "app_key": "global",
        "steps": [
            {"action": "hotkey", "keys": ["ctrl", "v"]},
            {"action": "wait", "seconds": 0.4},
        ],
    },
]

_CONTINUOUS_RE = re.compile(
    r"\b(drone|uav|quadcopter|mavlink|px4|tello|hover|fly|flight|pilot|throttle|yaw|pitch|roll|"
    r"robot|rover|arm|joystick|3d|minecraft|fps|drive|driving|steer|racing|simulator|airsim|gazebo)\b",
    re.IGNORECASE,
)
_SPATIAL_RE = re.compile(
    r"\b(draw|paint|canvas|sketch|diagram|figma|cad|blender|map|minimap|pin|openguessr|geoguessr|"
    r"crop|zoom|pan|design|logo|flag|illustration|board|chess|2048|tetris|photoshop|gimp|excalidraw)\b",
    re.IGNORECASE,
)
_SYMBOLIC_RE = re.compile(
    r"\b(python|script|csv|json|excel|spreadsheet|word|docx|folder|files|rename|parse|scrape|"
    r"api|rest|graphql|sql|database|calculate|compute|generate\s+file|terminal|shell|powershell|cli)\b",
    re.IGNORECASE,
)
_DISCRETE_UI_RE = re.compile(
    r"\b(store|ecommerce|e-commerce|shopify|woocommerce|product|checkout|cart|website|web\s+app|"
    r"form|signup|register|dashboard|settings|admin|account|email|upload|publish|book|search|compare|rent)\b",
    re.IGNORECASE,
)


def classify_regime(
    goal: str,
    surface_kind: str = "",
    window_title: str = "",
    has_structured_api: bool = False,
) -> str:
    """Classify any task/environment into one of the 4 universal Control Regimes."""
    text = f"{goal or ''} {window_title or ''}"
    sk = (surface_kind or "").strip().lower()

    if _CONTINUOUS_RE.search(text):
        return REGIME_CONTINUOUS_CONTROL
    if sk == "terminal_cli" or (has_structured_api and not _DISCRETE_UI_RE.search(text)):
        return REGIME_SYMBOLIC
    if _DISCRETE_UI_RE.search(text) and not _SPATIAL_RE.search(goal or ""):
        return REGIME_DISCRETE_UI
    if _SPATIAL_RE.search(text) or sk in {"browser_canvas", "desktop_canvas"}:
        return REGIME_SPATIAL_CANVAS
    if _SYMBOLIC_RE.search(text):
        return REGIME_SYMBOLIC
    if sk in {"browser_dom", "desktop_uia"}:
        return REGIME_DISCRETE_UI
    return REGIME_DISCRETE_UI


def bootstrap_in_vitro_competence(
    memory_store: Optional[EpisodicMemoryStore] = None,
    skill_synth: Optional[SkillSynthesizer] = None,
) -> Tuple[int, int]:
    """Idempotently seed universal regime priors & reusable macros into local memory stores.

    Uses distinct `regime:<name>` scopes in EpisodicMemoryStore so user-taught `'global'` rules
    remain uncluttered while regime-specific recall stays <2ms and laser-focused.
    """
    rules_added = 0
    skills_added = 0

    if memory_store is not None:
        for regime_key, rules in IN_VITRO_PRIORS.items():
            scope = f"regime:{regime_key}"
            for idx, text in enumerate(rules):
                _, is_new = memory_store.remember_rule(
                    rule_text=text,
                    scope=scope,
                    source="in_vitro",
                    priority=20 - min(idx, 10),
                )
                if is_new:
                    rules_added += 1

    if skill_synth is not None:
        for spec in SEEDED_ACTION_SKILLS:
            name = str(spec["name"])
            if skill_synth.get(name) is None:
                ok, _, _ = skill_synth.register_action_skill(
                    name=name,
                    description=str(spec["description"]),
                    steps=list(spec["steps"]),  # type: ignore[arg-type]
                    app_key=str(spec.get("app_key", "global")),
                )
                if ok:
                    skills_added += 1

    return rules_added, skills_added


def format_regime_brief(
    regime: str,
    goal: str = "",
    app_key: str = "",
    memory_store: Optional[EpisodicMemoryStore] = None,
    max_regime_rules: int = 4,
) -> str:
    """Return a compact, high-density operational brief for the active regime + recalled lessons."""
    reg = regime if regime in ALL_REGIMES else REGIME_DISCRETE_UI
    lines: List[str] = [f"ACTIVE_REGIME: {reg}"]

    # Core epistemic invariant (top 2 global laws) + top regime-specific laws
    for r in IN_VITRO_PRIORS["global"][:2]:
        lines.append(f"- {r}")
    for r in IN_VITRO_PRIORS.get(reg, [])[:max_regime_rules]:
        lines.append(f"- {r}")

    if memory_store is not None:
        # Recall user rules & app episodes (excluding raw regime: scopes already summarized above)
        recalled = memory_store.recall(query=goal, app_key=app_key, limit=6)
        extra = [it for it in recalled if not it.startswith("[regime:") and not it.startswith("[rule:regime:")]
        if extra:
            lines.append("RECALLED_EXPERIENCE:")
            for it in extra[:4]:
                lines.append(f"- {it}")

    return "\n".join(lines)
