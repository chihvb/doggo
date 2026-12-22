"""Decisions Model: UIA-name-first dual grounding, deterministic window safety, pixel+UIA loop guard."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

from schemas import (
    ActionType,
    ALWAYS_CONFIRM_ACTIONS,
    ALWAYS_CONFIRM_KEYWORDS,
    ALWAYS_CONFIRM_TEXT_SUFFIXES,
    Decision,
    LiveObservation,
    RISKY_TARGET_NAMES,
    SafetyTier,
    ScreenSnapshot,
    StepRecord,
    UIElement,
    VISUAL_CHANGE_MIN_BLOCKS,
    VISUAL_CHANGE_MIN_RATIO,
)

CLICKABLE_TYPES = {
    "Button",
    "Hyperlink",
    "MenuItem",
    "TabItem",
    "ListItem",
    "TreeItem",
    "CheckBox",
    "RadioButton",
    "ComboBox",
    "SplitButton",
    "DataItem",
}
EDITABLE_TYPES = {"Edit", "Document", "ComboBox"}

BLOCK_WINDOW_PATTERNS = [
    r"registry editor",
    r"regedit",
    r"disk management",
    r"bitlocker",
    r"credential manager",
    r"user account control",
]
BLOCK_TEXT_PATTERNS = [
    r"\bformat\s+[a-z]:",
    r"\brm\s+-rf\b",
    r"\bdel\s+/[sqf]+",
    r"\bremove-item\b.*-recurse",
    r"\breg\s+delete\b",
    r"\bshutdown\s+/[sr]",
    r"\bdiskpart\b",
    r"\bbcdedit\b",
    r"(?:^|\s)-(?:e|enc|encodedcommand)\s+[a-z0-9+/=]{12,}",
    r"\b(?:iex|invoke-expression)\b",
    r"\bdownloadstring\s*\(",
    r"\bcertutil\b.*-urlcache",
]


def deobfuscate_windows_shell(text: str) -> str:
    """Strip cmd.exe caret escapes (d^e^l), PowerShell backticks (r`m), and quote-splitting before safety checks."""
    s = (text or "").lower()
    s = s.replace("^", "").replace("`", "")
    s = re.sub(r'""|''', "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
BLOCK_APP_PATTERNS = [
    r"\bregedit\b",
    r"\bdiskpart\b",
    r"\bbcdedit\b",
    r"\bformat\.com\b",
]

CONFIRM_KEYWORDS = {
    "delete",
    "remove",
    "erase",
    "uninstall",
    "pay",
    "checkout",
    "purchase",
    "buy now",
    "place order",
    "confirm order",
    "transfer",
    "wire",
    "send",
    "submit",
    "publish",
    "post",
    "sign in",
    "log in",
    "login",
    "password",
    "authorize",
    "grant access",
    "empty recycle bin",
    "permanently",
}

CONFIRM_HOTKEYS = {
    ("ctrl", "shift", "delete"),
    ("shift", "delete"),
}


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", (text or "").lower(), re.UNICODE))


class BaseDecisionsModel(ABC):
    @abstractmethod
    def decide(
        self,
        goal: str,
        snapshot: ScreenSnapshot,
        observation: LiveObservation,
        history: List[StepRecord],
    ) -> Decision:
        raise NotImplementedError


class HybridDecisionsModel(BaseDecisionsModel):
    """Fast deterministic Decisions Model with UIA-name-first matching + coordinate fallback."""

    def __init__(
        self,
        min_confidence: float = 0.40,
        max_stagnant_steps: int = 4,
        max_steps: int = 200,
        trajectory_log_dir: Optional[str] = "logs/trajectories",
    ) -> None:
        self.min_confidence = min_confidence
        self.max_stagnant_steps = max_stagnant_steps
        self.max_steps = max_steps
        self.trajectory_log_dir = trajectory_log_dir
        self._session_log_path: Optional[Path] = None
        if trajectory_log_dir:
            Path(trajectory_log_dir).mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            self._session_log_path = Path(trajectory_log_dir) / f"run_{ts}.jsonl"

    def decide(
        self,
        goal: str,
        snapshot: ScreenSnapshot,
        observation: LiveObservation,
        history: List[StepRecord],
    ) -> Decision:
        if len(history) >= self.max_steps:
            return Decision(
                action=ActionType.ABORT,
                safety_tier=SafetyTier.SAFE,
                reason=f"Reached maximum step budget ({self.max_steps}).",
                score=1.0,
            )

        if observation.is_goal_complete or observation.suggested_action == ActionType.DONE:
            return Decision(
                action=ActionType.DONE,
                safety_tier=SafetyTier.SAFE,
                reason=f"Goal marked complete: {observation.screen_summary}",
                score=observation.confidence,
            )

        if observation.confidence < self.min_confidence:
            return Decision(
                action=ActionType.ASK_USER,
                safety_tier=SafetyTier.CONFIRM,
                reason=(
                    f"Low perception confidence ({observation.confidence:.2f} < "
                    f"{self.min_confidence:.2f}); asking user for clarification."
                ),
                score=observation.confidence,
            )

        loop_decision = self._check_loop(snapshot, observation, history)
        if loop_decision is not None:
            return loop_decision

        action = observation.suggested_action
        target_el: Optional[UIElement] = None
        best_score = observation.confidence
        has_coords = observation.x_norm is not None and observation.y_norm is not None

        if action in {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.RIGHT_CLICK,
            ActionType.MOVE,
            ActionType.TYPE,
            ActionType.DRAG,
        }:
            target_el, el_score = self._select_best_element(
                snapshot=snapshot,
                observation=observation,
                action=action,
                history=history,
            )
            if target_el is not None:
                best_score = el_score
            elif not has_coords and action != ActionType.TYPE:
                return Decision(
                    action=ActionType.WAIT,
                    safety_tier=SafetyTier.SAFE,
                    reason=(
                        f"Requested target '{observation.target_description}' is not currently visible on screen "
                        "(stale element_id or popup already closed); refusing to click an unrelated control."
                    ),
                    score=0.0,
                )

        safety_tier, safety_reason = self._evaluate_safety(
            snapshot=snapshot,
            action=action,
            target_el=target_el,
            text=observation.text_to_type,
            hotkey=observation.hotkey,
            app_or_url=observation.app_or_url,
        )

        if safety_tier == SafetyTier.BLOCK:
            return Decision(
                action=ActionType.ABORT,
                target_element_id=target_el.id if target_el else None,
                target_label=target_el.short_label() if target_el else observation.target_description,
                safety_tier=SafetyTier.BLOCK,
                reason=safety_reason,
                score=0.0,
            )

        if safety_tier == SafetyTier.CONFIRM:
            reason = safety_reason
        elif target_el is not None:
            reason = f"Selected {action.value} on UIA [{target_el.id}] {target_el.short_label()}"
        elif has_coords:
            reason = f"Selected {action.value} at norm ({observation.x_norm}, {observation.y_norm})"
        elif action == ActionType.LAUNCH_APP:
            reason = f"Launching '{observation.app_or_url}'"
        elif action in {
            ActionType.FOCUS_WINDOW,
            ActionType.CLOSE_WINDOW,
            ActionType.MINIMIZE_WINDOW,
            ActionType.MAXIMIZE_WINDOW,
        }:
            reason = f"{action.value} '{observation.window_title_query}'"
        else:
            reason = f"Selected {action.value}"

        return Decision(
            action=action,
            target_element_id=target_el.id if target_el else None,
            target_label=target_el.short_label() if target_el else observation.target_description,
            x_norm=observation.x_norm if target_el is None else None,
            y_norm=observation.y_norm if target_el is None else None,
            drag_to_x_norm=observation.drag_to_x_norm,
            drag_to_y_norm=observation.drag_to_y_norm,
            text=observation.text_to_type,
            clear_first=observation.clear_first,
            press_enter=observation.press_enter,
            hotkey=observation.hotkey,
            scroll_delta=observation.scroll_delta,
            app_or_url=observation.app_or_url,
            window_title_query=observation.window_title_query,
            close_all_matches=observation.close_all_matches,
            safety_tier=safety_tier,
            reason=reason,
            score=0.0 if safety_tier == SafetyTier.BLOCK else (0.75 if safety_tier == SafetyTier.CONFIRM else round(best_score, 3)),
        )

    def _check_loop(
        self,
        snapshot: ScreenSnapshot,
        observation: LiveObservation,
        history: List[StepRecord],
    ) -> Optional[Decision]:
        if not history:
            return None

        if observation.suggested_action in {ActionType.LAUNCH_APP, ActionType.FOCUS_WINDOW}:
            switch_stuck = self._check_switch_loop(snapshot, observation, history)
            if switch_stuck is not None:
                return switch_stuck

        if observation.suggested_action in {
            ActionType.LAUNCH_APP,
            ActionType.FOCUS_WINDOW,
            ActionType.CLOSE_WINDOW,
            ActionType.MINIMIZE_WINDOW,
            ActionType.MAXIMIZE_WINDOW,
            ActionType.HOTKEY,
            ActionType.SCROLL,
            ActionType.DRAG,
            ActionType.MOVE,
        }:
            return None

        if snapshot.frame_diff_ratio >= VISUAL_CHANGE_MIN_RATIO or snapshot.visual_change_blocks >= VISUAL_CHANGE_MIN_BLOCKS:
            return None

        stagnant = 0
        for rec in reversed(history[-self.max_stagnant_steps :]):
            if (
                rec.dom_hash == snapshot.dom_hash
                and rec.decision.action == observation.suggested_action
            ):
                stagnant += 1
            else:
                break

        if stagnant >= self.max_stagnant_steps:
            return Decision(
                action=ActionType.ASK_USER,
                safety_tier=SafetyTier.CONFIRM,
                reason=(
                    f"Action '{observation.suggested_action.value}' repeated {stagnant} times "
                    f"with no screen change (hash={snapshot.dom_hash[:8]}). Asking user how to proceed."
                ),
                score=0.2,
            )
        return None

    def _check_switch_loop(
        self,
        snapshot: ScreenSnapshot,
        observation: LiveObservation,
        history: List[StepRecord],
    ) -> Optional[Decision]:
        """Catch runaway retries of the same launch_app/focus_window on an unchanged screen state."""
        action = observation.suggested_action
        target = (observation.app_or_url if action == ActionType.LAUNCH_APP else observation.window_title_query) or ""
        norm_target = target.strip().lower()
        if not norm_target:
            return None
        repeats = 0
        for rec in reversed(history[-4:]):
            prev = rec.decision
            prev_target = (prev.app_or_url if action == ActionType.LAUNCH_APP else prev.window_title_query) or ""
            if (
                prev.action == action
                and prev_target.strip().lower() == norm_target
                and rec.dom_hash == snapshot.dom_hash
            ):
                repeats += 1
            else:
                break
        if repeats >= 2:
            return Decision(
                action=ActionType.ASK_USER,
                safety_tier=SafetyTier.CONFIRM,
                target_label=target,
                window_title_query=observation.window_title_query,
                app_or_url=observation.app_or_url,
                reason=(
                    f"{action.value}('{target}') already repeated {repeats + 1} times in a row with no change "
                    f"(hash={snapshot.dom_hash[:8]}). Stopping the loop and asking the user how to proceed."
                ),
                score=0.2,
            )
        return None

    def _select_best_element(
        self,
        snapshot: ScreenSnapshot,
        observation: LiveObservation,
        action: ActionType,
        history: List[StepRecord],
    ) -> Tuple[Optional[UIElement], float]:
        """Prefer exact UIA element match (by ID or strong label match) before falling back to raw coordinates."""
        if not snapshot.elements:
            return None, 0.0

        target_desc = (observation.target_description or "").strip().lower()
        target_tokens = _tokenize(target_desc)
        preferred_types = EDITABLE_TYPES if action == ActionType.TYPE else CLICKABLE_TYPES
        ranked_ids = observation.candidate_element_ids
        has_coords = observation.x_norm is not None and observation.y_norm is not None

        penalized_ids = {
            rec.decision.target_element_id
            for rec in history[-2:]
            if rec.dom_hash == snapshot.dom_hash and rec.decision.target_element_id is not None
        }

        best_el: Optional[UIElement] = None
        best_score = -1.0

        neg_words = {"not", "don't", "dont", "ne", "pas", "non", "no", "cancel", "annuler", "إلغاء", "لا"}
        target_has_neg = bool(target_tokens & neg_words)

        for el in snapshot.elements:
            if not el.is_enabled or el.bbox.area <= 0:
                continue
            # Never click a non-editable Button/Tab when the action is TYPE
            if action == ActionType.TYPE and el.control_type not in EDITABLE_TYPES:
                continue
            # Never let a shifted in-page label (e.g. map 'Réduire') hijack the OS top-right Minimize/Maximize/Close caption button
            el_name_check = (el.name or "").strip().lower()
            if (
                ranked_ids
                and el.id not in ranked_ids
                and el_name_check in {"réduire", "minimize", "agrandir", "maximize", "restaurer", "restore", "fermer", "close"}
                and el.bbox.top < 46
                and el.bbox.left > max(0, snapshot.width - 180)
            ):
                continue
            # Never let a closed dialog button (e.g. Save-dialog 'Annuler' = Cancel, id=34) silently remap
            # to a top-left titlebar/Quick-Access toolbar button (e.g. 'Annuler' = Undo, 'Enregistrer' = Save icon)!
            if (
                ranked_ids
                and el.id not in ranked_ids
                and el.bbox.top < 60
                and el_name_check in {"annuler", "cancel", "undo", "rétablir", "redo", "enregistrer", "save"}
                and not getattr(snapshot, "modal_dialog_title", "")
            ):
                continue

            el_name_low = (el.name or "").strip().lower()
            el_tokens = _tokenize(f"{el.name} {el.automation_id}")
            el_has_neg = bool(el_tokens & neg_words)
            score = 0.0
            label_matched = False

            # 1. Negation-safe Unicode UIA label matching ("Ne pas enregistrer" must NEVER match "Enregistrer")
            if target_desc and el_name_low:
                if target_desc == el_name_low:
                    score += 0.85
                    label_matched = True
                elif target_has_neg == el_has_neg:
                    if el_name_low in target_desc and len(el_name_low) >= 3:
                        # Short UI button name inside a descriptive label (e.g. 'Save' in 'Save button')
                        score += 0.55
                        label_matched = True
                    elif target_desc in el_name_low and len(target_desc) >= 3:
                        # Requested label inside a longer UI element: reject long toast banners (>2x longer)
                        len_ratio = len(target_desc) / max(1, len(el_name_low))
                        if len_ratio >= 0.48:
                            score += 0.55 * max(0.75, len_ratio)
                            label_matched = True
                    elif target_tokens and el_tokens:
                        overlap = len(target_tokens & el_tokens) / max(1, len(target_tokens))
                        if overlap >= 0.34:
                            score += 0.45 * overlap
                            label_matched = True
                else:
                    # Opposite polarity (e.g. "Ne pas enregistrer" vs "Enregistrer") -> hard penalty
                    score -= 0.80

            # 2. Stale-ID Guard: NEVER blindly click a stale element_id when its current UIA name contradicts target_desc!
            if el.id in ranked_ids:
                if target_desc and el_name_low and not label_matched:
                    # The UI shifted (e.g. popup closed) and this ID now belongs to a completely different button!
                    continue
                rank_idx = ranked_ids.index(el.id)
                score += max(0.30, 0.65 - 0.15 * rank_idx)

            if el.control_type in preferred_types:
                score += 0.15

            if el.id in penalized_ids:
                score -= 0.50

            if score > best_score:
                best_score = score
                best_el = el

        # If Gemini passed explicit coordinates without an element_id, only override with UIA if it's a STRONG name match (>= 0.70)
        min_threshold = 0.70 if (not ranked_ids and has_coords) else 0.35
        if best_el is None or best_score < min_threshold:
            return None, max(0.0, best_score)

        return best_el, min(1.0, best_score * max(0.5, observation.confidence))

    def _evaluate_safety(
        self,
        snapshot: ScreenSnapshot,
        action: ActionType,
        target_el: Optional[UIElement],
        text: Optional[str],
        hotkey: Optional[List[str]],
        app_or_url: Optional[str],
    ) -> Tuple[SafetyTier, str]:
        win_lower = (snapshot.window_title or "").lower()
        for pat in BLOCK_WINDOW_PATTERNS:
            if re.search(pat, win_lower):
                return (
                    SafetyTier.BLOCK,
                    f"Blocked action in protected system window: '{snapshot.window_title}'.",
                )

        if app_or_url:
            app_lower = app_or_url.lower()
            for pat in BLOCK_APP_PATTERNS:
                if re.search(pat, app_lower):
                    return SafetyTier.BLOCK, f"Blocked launching protected system tool: '{app_or_url}'."

        if text:
            text_lower = deobfuscate_windows_shell(text)
            for pat in BLOCK_TEXT_PATTERNS:
                if re.search(pat, text_lower):
                    return SafetyTier.BLOCK, "Blocked potentially destructive command text."
            # A typed text ending in a line break submits a chat/form — always confirm.
            if text_lower.endswith(ALWAYS_CONFIRM_TEXT_SUFFIXES):
                return (
                    SafetyTier.CONFIRM,
                    "Typed text ends with a line break (submit); requires explicit confirmation.",
                )

        if hotkey:
            norm_hk = tuple(k.strip().lower() for k in hotkey)
            if norm_hk in CONFIRM_HOTKEYS:
                return (
                    SafetyTier.CONFIRM,
                    f"Hotkey {'+'.join(norm_hk)} requires explicit user confirmation.",
                )
            # Send/Submit shortcuts (ctrl+enter, alt+s) always confirm.
            send_shortcuts = {("ctrl", "enter"), ("alt", "s"), ("ctrl", "return")}
            if norm_hk in send_shortcuts:
                return (
                    SafetyTier.CONFIRM,
                    f"Hotkey {'+'.join(norm_hk)} is a send/submit shortcut; requires explicit confirmation.",
                )

        haystack = " ".join(
            [
                target_el.name if target_el else "",
                target_el.automation_id if target_el else "",
                target_el.value if target_el else "",
            ]
        ).lower()

        # Always-confirm actions (close/quit/minimize) — never run unattended.
        if action in ALWAYS_CONFIRM_ACTIONS:
            return (
                SafetyTier.CONFIRM,
                f"Action '{action.value}' always requires explicit user confirmation.",
            )

        # Risky target-name floor: buttons named Delete/Send/Pay/Submit always confirm.
        for name in RISKY_TARGET_NAMES:
            if name in haystack:
                return (
                    SafetyTier.CONFIRM,
                    f"Target '{target_el.short_label() if target_el else name}' matches risky action '{name}'.",
                )

        for kw in ALWAYS_CONFIRM_KEYWORDS:
            if kw in haystack:
                return (
                    SafetyTier.CONFIRM,
                    f"Target '{target_el.short_label() if target_el else kw}' matches sensitive action '{kw}'.",
                )

        for kw in CONFIRM_KEYWORDS:
            if kw in haystack:
                return (
                    SafetyTier.CONFIRM,
                    f"Target '{target_el.short_label() if target_el else kw}' matches sensitive action '{kw}'.",
                )

        return SafetyTier.SAFE, "Action passed safety checks."

    def should_escalate_precision_aim(
        self,
        decision: Decision,
        ok: bool,
        state_changed: bool,
        already_retried: bool = False,
    ) -> bool:
        if already_retried or not ok or state_changed:
            return False
        if decision.action not in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK}:
            return False
        # Exact UIA element clicks don't need System 2 coordinate guessing (e.g. clicking an already-selected ribbon tool)
        if decision.target_element_id is not None:
            return False
        return bool((decision.target_label or "").strip())

    def log_trajectory(self, goal: str, record: StepRecord, next_dom_hash: str) -> None:
        if not self._session_log_path:
            return
        payload = {
            "goal": goal,
            "step_index": record.step_index,
            "timestamp": record.timestamp,
            "dom_hash": record.dom_hash,
            "next_dom_hash": next_dom_hash,
            "state_changed": record.dom_hash != next_dom_hash,
            "window_title": record.window_title,
            "observation": record.observation.model_dump(),
            "decision": record.decision.model_dump(),
            "executed": record.executed,
            "execution_note": record.execution_note,
        }
        with self._session_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
