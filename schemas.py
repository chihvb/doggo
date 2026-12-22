"""Strict data contracts between Windows UIA/Win32 bridge, Browser DOM CDP, Gemini 4 Live, Decisions Model, and System 2."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class SafetyTier(str, Enum):
    SAFE = "SAFE"
    CONFIRM = "CONFIRM"
    BLOCK = "BLOCK"


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    DRAG = "drag"
    TYPE = "type"
    HOTKEY = "hotkey"
    SCROLL = "scroll"
    LAUNCH_APP = "launch_app"
    FOCUS_WINDOW = "focus_window"
    CLOSE_WINDOW = "close_window"
    MINIMIZE_WINDOW = "minimize_window"
    MAXIMIZE_WINDOW = "maximize_window"
    WAIT = "wait"
    ASK_USER = "ask_user"
    DONE = "done"
    ABORT = "abort"


class BoundingBox(BaseModel):
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)


class UIElement(BaseModel):
    id: int = Field(..., description="1-based Set-of-Mark ID drawn on screen")
    name: str = ""
    control_type: str = "Unknown"
    automation_id: str = ""
    bbox: BoundingBox
    is_enabled: bool = True
    is_selected: Optional[bool] = None
    value: str = ""

    def short_label(self) -> str:
        label = self.name or self.automation_id or self.value or self.control_type
        return label.strip()[:80]


class BrowserDOMElement(BaseModel):
    dom_id: int = Field(..., description="1-based temporary data-gemini-dom-id in active Chromium tab")
    tag: str = ""
    role: str = ""
    name: str = ""
    placeholder: str = ""
    href: str = ""
    value: str = ""
    editable: bool = False
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0

    def compact_line(self) -> str:
        label = self.name or self.placeholder or self.value or self.role or self.tag
        extras: List[str] = []
        if self.editable:
            extras.append("editable")
        if self.placeholder and self.placeholder != label:
            extras.append(f"ph='{self.placeholder[:30]}'")
        if self.value and self.value != label:
            extras.append(f"val='{self.value[:30]}'")
        if self.href:
            extras.append(f"href='{self.href[:55]}'")
        ext = f" ({', '.join(extras)})" if extras else ""
        return f"[DOM #{self.dom_id}] <{self.tag}> {label[:70]}{ext}"


class WindowInfo(BaseModel):
    hwnd: int
    title: str
    is_minimized: bool = False
    pid: int = 0
    start_time: float = 0.0

    @property
    def identity(self) -> Tuple[int, int, float]:
        """Input-target identity: (hwnd, pid, process creation time).

        Two windows can share a title (e.g. 15 "Hôte contextuel" notepads, or
        "Sans titre - Paint - Chrome" as tabs switch). Identity binds input to
        the exact OS window instance instead of fragile title text.
        """
        return (self.hwnd, self.pid, self.start_time)


class ScreenSnapshot(BaseModel):
    timestamp: float
    window_title: str = ""
    process_name: str = ""
    browser_url: str = ""
    modal_dialog_title: str = ""
    mon_left: int = 0
    mon_top: int = 0
    width: int
    height: int
    cursor_px: Optional[Tuple[int, int]] = None
    cursor_x_norm: Optional[int] = None
    cursor_y_norm: Optional[int] = None
    cursor_element_label: str = ""
    frame_diff_ratio: float = 0.0
    visual_change_blocks: int = 0
    local_roi_diff: float = 0.0
    local_roi_changed_pixels: int = 0
    surface_kind: str = ""
    grounding_strategy: str = ""
    surface_hint: str = ""
    elements: List[UIElement] = Field(default_factory=list)
    dom_elements: List[BrowserDOMElement] = Field(default_factory=list)
    open_windows: List[WindowInfo] = Field(default_factory=list)
    # Visible text (name, left, top, right, bottom). Never offered as a target; read by the trap check.
    page_text: List[Tuple[str, int, int, int, int]] = Field(default_factory=list)
    dom_hash: str
    som_jpeg_bytes: bytes = Field(default=b"", exclude=True)
    clean_jpeg_bytes: bytes = Field(default=b"", exclude=True)

    def get_element(self, elem_id: Optional[int]) -> Optional[UIElement]:
        if elem_id is None:
            return None
        for el in self.elements:
            if el.id == elem_id:
                return el
        return None

    def norm_to_screen_xy(self, x_norm: int, y_norm: int) -> Tuple[int, int]:
        max_w = max(1, self.width)
        max_h = max(1, self.height)
        xn = max(0, min(1000, int(round(x_norm))))
        yn = max(0, min(1000, int(round(y_norm))))
        x = self.mon_left + min(max_w - 1, int(round(xn / 1000.0 * (max_w - 1))))
        y = self.mon_top + min(max_h - 1, int(round(yn / 1000.0 * (max_h - 1))))
        return x, y

    def screen_xy_to_norm(self, x_px: int, y_px: int) -> Tuple[int, int]:
        max_w = max(1, self.width - 1)
        max_h = max(1, self.height - 1)
        xn = int(round((x_px - self.mon_left) / float(max_w) * 1000.0))
        yn = int(round((y_px - self.mon_top) / float(max_h) * 1000.0))
        return max(0, min(1000, xn)), max(0, min(1000, yn))

    def compact_element_table(self, limit: int = 65) -> str:
        lines = []
        if self.modal_dialog_title:
            lines.append(
                f"MODAL DIALOG ACTIVE: '{self.modal_dialog_title}' — handle this dialog FIRST before clicking behind it!"
            )
        lines.append(
            f"Active Window: {self.window_title or 'Desktop'} ({self.process_name or 'unknown'})"
        )
        if self.surface_kind:
            surf = f"Surface: {self.surface_kind} (strategy={self.grounding_strategy or 'auto'})"
            if self.surface_hint:
                surf += f" — {self.surface_hint}"
            lines.append(surf)
        if self.browser_url:
            lines.append(f"Active Browser URL: {self.browser_url}")
        if self.cursor_x_norm is not None and self.cursor_y_norm is not None:
            under = f" | Under cursor: {self.cursor_element_label}" if self.cursor_element_label else ""
            lines.append(f"Mouse Cursor: norm ({self.cursor_x_norm}, {self.cursor_y_norm}){under}")
        if self.open_windows:
            win_list = ", ".join(w.title[:45] for w in self.open_windows[:14])
            lines.append(f"Open Windows: {win_list}")
        if self.dom_elements:
            lines.append(
                "Live Browser DOM Elements (PREFER browser_click_dom / browser_type_dom with exact dom_id!):"
            )
            for dom_el in self.dom_elements[:limit]:
                lines.append(dom_el.compact_line())
        if self.elements:
            lines.append("Named Windows UIA Controls (use element_id or exact label):")
            for el in self.elements[: (25 if self.dom_elements else limit)]:
                if is_titlebar_close_element(el, self):
                    continue
                sel_tag = " [SELECTED]" if el.is_selected is True else ""
                lines.append(f"[{el.id}] {el.control_type}: {el.short_label()}{sel_tag}")
        elif not self.dom_elements:
            lines.append(
                "No UIA elements exposed for this window — use normalized (x_norm, y_norm) 0..1000 coordinates."
            )
        return "\n".join(lines)

    def compact_ref_tree(self, limit: int = 60) -> str:
        """vercel-labs/agent-desktop style ultra-compact @dN / @eN semantic accessibility refs (~3x fewer tokens)."""
        lines: List[str] = []
        if self.modal_dialog_title:
            lines.append(f"MODAL: '{self.modal_dialog_title}'")
        hdr = f"WIN: {self.window_title or 'Desktop'}"
        if self.browser_url:
            hdr += f" | URL: {self.browser_url[:80]}"
        lines.append(hdr)
        for d in self.dom_elements[:limit]:
            val = f' val="{d.value[:30]}"' if d.value else ""
            lines.append(f'@d{d.dom_id} {d.role or d.tag} "{(d.name or d.placeholder or "")[:50]}"{val}')
        rem = max(15, limit - len(self.dom_elements)) if self.dom_elements else limit
        for el in self.elements[:rem]:
            if is_titlebar_close_element(el, self):
                continue
            cx, cy = el.bbox.center
            xn, yn = self.screen_xy_to_norm(cx, cy)
            sel = " [SEL]" if el.is_selected is True else ""
            if el.control_type == "CheckBox" and el.is_selected is not None:
                sel = " [TICKED]" if el.is_selected else " [NOT TICKED]"
            val = f' val="{el.value[:40]}"' if el.value and el.value != el.short_label() else ""
            digit = _DIGIT_NAMES.get(el.short_label().strip().lower(), "")
            lines.append(f'@e{el.id} {el.control_type} "{el.short_label()[:50]}"{digit}{val} ({xn},{yn}){sel}')
        hidden = len(self.elements) - rem
        if hidden > 0:
            lines.append(f"({hidden} more controls are not listed. Never guess an element_id: use one listed here, or ground_click.)")
        return "\n".join(lines)


# A frame counts as visually changed when either enough of the screen changed (ratio) or a
# localized region changed perceptibly (blocks). Blocks catch thin canvas edits (Paint strokes,
# moved tiles) that a global average dilutes below the ratio threshold.
VISUAL_CHANGE_MIN_RATIO = 0.003
VISUAL_CHANGE_MIN_BLOCKS = 8
# Local ROI diff around the clicked pixel catches small toolbar/swatch/checkbox/pin state changes
# (e.g. Paint tool selected border, color swatch highlight, chess square highlight) that are <0.05% globally.
LOCAL_ROI_CHANGE_MIN_RATIO = 0.012
LOCAL_ROI_CHANGE_MIN_PIXELS = 24

# dwExtraInfo tag stamped on every synthetic SendInput record the agent injects.
# Low-level hooks ignore tagged events so the agent's own input never counts as
# a human takeover or toward Esc×2. Any other program's input (untagged) counts
# as the user's — the safe side.
INPUT_TAG = 0xF0F0F0F0

# Keypad buttons are named in the UI language ("Un", "Quatre"); models mixed them up. Show the digit too.
_DIGIT_NAMES = {
    w: f" (= {d})"
    for d, words in {
        "0": ("zero", "zéro"), "1": ("one", "un"), "2": ("two", "deux"), "3": ("three", "trois"), "4": ("four", "quatre"),
        "5": ("five", "cinq"), "6": ("six",), "7": ("seven", "sept"), "8": ("eight", "huit"), "9": ("nine", "neuf"),
        "×": ("multiply by", "multiplier par"), "÷": ("divide by", "diviser par"), "+": ("plus",), "−": ("minus", "moins"),
        "=": ("equals", "est égal à"),
    }.items()
    for w in words
}

_TITLEBAR_CLOSE_NAMES = {
    "close",
    "fermer",
    "close window",
    "fermer la fenêtre",
    "fermer la fenetre",
    "quit",
    "quitter",
    "exit",
}


def is_titlebar_close_element(el: UIElement, snapshot: ScreenSnapshot) -> bool:
    """True if `el` is a top-right application titlebar Close/Fermer X button (NOT a webpage/modal popup button)."""
    if getattr(snapshot, "modal_dialog_title", ""):
        return False
    name_low = (el.name or "").strip().lower()
    if name_low not in _TITLEBAR_CLOSE_NAMES:
        return False
    if el.control_type and el.control_type not in {"Button", "MenuItem"}:
        return False
    w = max(1, int(snapshot.width or 1920))
    return el.bbox.top <= 68 and el.bbox.left >= max(400, int(w * 0.84))


# Always-confirm combos: destructive / final actions the model must never run
# unattended, even when confirmations=False. Mirror Freefall's gate.
ALWAYS_CONFIRM_ACTIONS = {
    ActionType.CLOSE_WINDOW,
    ActionType.MINIMIZE_WINDOW,
}
ALWAYS_CONFIRM_KEYWORDS = {
    "quit", "close", "exit", "sign out", "log out", "shutdown", "restart",
    "delete", "remove", "erase", "uninstall", "empty recycle bin",
}
# Targets whose name alone is a risk floor — always confirm regardless of action.
RISKY_TARGET_NAMES = {
    "delete", "supprimer", "remove", "envoyer", "send", "payer", "pay",
    "checkout", "acheter", "buy", "submit", "valider", "confirmer",
}
# A typed text ending in a line break into a chat/input field is sensitive.
ALWAYS_CONFIRM_TEXT_SUFFIXES = ("\n", "\r\n", "\r")


def snapshots_differ(before: Optional[ScreenSnapshot], after: ScreenSnapshot) -> bool:
    """True when the DOM, visible global pixels, or local click-ROI pixels changed between two snapshots."""
    if before is not None and after.dom_hash != before.dom_hash:
        return True
    if after.frame_diff_ratio >= VISUAL_CHANGE_MIN_RATIO:
        return True
    if after.visual_change_blocks >= VISUAL_CHANGE_MIN_BLOCKS:
        return True
    return (
        after.local_roi_diff >= LOCAL_ROI_CHANGE_MIN_RATIO
        and after.local_roi_changed_pixels >= LOCAL_ROI_CHANGE_MIN_PIXELS
    )


class LiveObservation(BaseModel):
    """Structured perception payload emitted by gemini-4-live via tool call."""

    screen_summary: str = Field(..., description="Brief description of what is visible on screen")
    suggested_action: ActionType = Field(default=ActionType.CLICK)
    candidate_element_ids: List[int] = Field(default_factory=list)
    target_description: str = ""
    x_norm: Optional[int] = Field(default=None, ge=0, le=1000)
    y_norm: Optional[int] = Field(default=None, ge=0, le=1000)
    drag_to_x_norm: Optional[int] = Field(default=None, ge=0, le=1000)
    drag_to_y_norm: Optional[int] = Field(default=None, ge=0, le=1000)
    text_to_type: Optional[str] = None
    clear_first: bool = False
    press_enter: bool = False
    hotkey: Optional[List[str]] = None
    scroll_delta: int = 0
    app_or_url: Optional[str] = None
    window_title_query: Optional[str] = None
    close_all_matches: bool = False
    is_goal_complete: bool = False
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class Decision(BaseModel):
    """Deterministic action chosen by the Decisions Model."""

    action: ActionType
    target_element_id: Optional[int] = None
    target_label: str = ""
    x_norm: Optional[int] = None
    y_norm: Optional[int] = None
    drag_to_x_norm: Optional[int] = None
    drag_to_y_norm: Optional[int] = None
    text: Optional[str] = None
    clear_first: bool = False
    press_enter: bool = False
    hotkey: Optional[List[str]] = None
    scroll_delta: int = 0
    app_or_url: Optional[str] = None
    window_title_query: Optional[str] = None
    close_all_matches: bool = False
    safety_tier: SafetyTier = SafetyTier.SAFE
    reason: str = ""
    score: float = 0.0
    # Input-target identity (hwnd, pid, start_time) the snapshot was taken of.
    # Binding input to this instance prevents retyping into a different window
    # that stole the foreground under the same title.
    input_target_hwnd: Optional[int] = None
    input_target_pid: Optional[int] = None
    input_target_start_time: Optional[float] = None
    # When True, System 2 must visually verify the outcome before the goal
    # proceeds (Freefall-style `check` step) after this action.
    require_verified_outcome: bool = False


class StepRecord(BaseModel):
    step_index: int
    timestamp: float
    dom_hash: str
    window_title: str
    observation: LiveObservation
    decision: Decision
    executed: bool = False
    execution_note: str = ""
