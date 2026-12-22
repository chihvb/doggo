"""Generalizable Agent Abstractions: ActionOutcome, ControlPhysics, and PhaseBudgetTracker.

Provides closed-loop outcome verification, empirical input-physics adaptation (tap vs hold,
camera ranges, unpause coordinates), and budgeted phase-pivot enforcement across both
Decision2Driver (desktop/browser) and RealtimeAutonomousController (3D/canvas/games).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional
from collections import deque


@dataclass
class ActionOutcome:
    """Unified closed-loop verification result for any executed action across all channels."""

    action: str
    channel: str = "visual"  # dom | uia | com | visual | motor
    succeeded: bool = False
    delta: float = 0.0
    reason: str = ""

    def to_compact_str(self) -> str:
        status = "OK" if self.succeeded else "NO_EFFECT"
        return f"{self.channel}:{self.action}->{status}(delta={self.delta:.3f})"


@dataclass
class ControlPhysics:
    """Empirically adapted input-physics profile for an app, viewport, or game."""

    app_key: str = "default"
    pointer_lock: bool = True
    click_mode: str = "tap"  # "tap" (discrete clicks) | "hold" (sustained mousedown)
    yaw_max_px: int = 480
    pitch_max_px: int = 220
    unpause_y_ratio: float = 0.42
    hold_whiffs: int = 0
    tap_hits: int = 0
    hold_hits: int = 0
    tap_whiffs: int = 0
    notes: List[str] = field(default_factory=list)

    def record_click_outcome(self, action_kind: str, hit: bool) -> Optional[str]:
        """Adapt click_mode ('tap' vs 'hold') empirically from observed crosshair/region diffs."""
        is_hold = action_kind == "mine_hold"
        if is_hold:
            if hit:
                self.hold_hits += 1
            else:
                self.hold_whiffs += 1
            # Auto-adapt: if holding left mouse repeatedly yields no change, switch to discrete tap
            if self.click_mode == "hold" and self.hold_whiffs >= 2 and self.hold_hits == 0:
                self.click_mode = "tap"
                note = "Adapted click_mode hold->tap after repeated zero-effect holds"
                if note not in self.notes:
                    self.notes.append(note)
                return note
        else:
            if hit:
                self.tap_hits += 1
            else:
                self.tap_whiffs += 1
            if self.click_mode == "tap" and self.tap_whiffs >= 4 and self.tap_hits == 0 and self.hold_hits > 0:
                self.click_mode = "hold"
                note = "Adapted click_mode tap->hold from observed hold hits"
                if note not in self.notes:
                    self.notes.append(note)
                return note
        return None

    def to_prompt_dict(self) -> Dict[str, object]:
        return {
            "app_key": self.app_key,
            "click_mode": self.click_mode,
            "yaw_max_px": self.yaw_max_px,
            "pitch_max_px": self.pitch_max_px,
            "notes": self.notes[-3:],
        }


@dataclass
class PhaseBudgetTracker:
    """Enforces progress budgets on tactical phases so planners never loop indefinitely."""

    current_phase: str = "navigate"
    cycles_in_phase: int = 0
    progress_in_phase: int = 0
    max_stale_cycles: int = 2
    recent_outcomes: Deque[ActionOutcome] = field(default_factory=lambda: deque(maxlen=8))
    phase_history: List[str] = field(default_factory=list)

    def record_outcome(self, outcome: ActionOutcome) -> None:
        self.recent_outcomes.append(outcome)
        if outcome.succeeded:
            self.progress_in_phase += 1

    def advance_cycle(self, new_phase: Optional[str] = None, progress_delta: int = 0) -> Optional[str]:
        """Record a planner cycle; return a mandatory pivot directive if phase stalled."""
        if new_phase and new_phase != self.current_phase:
            self.phase_history.append(f"{self.current_phase}({self.cycles_in_phase}c,{self.progress_in_phase}p)")
            self.current_phase = new_phase
            self.cycles_in_phase = 1
            self.progress_in_phase = max(0, progress_delta)
            return None

        self.cycles_in_phase += 1
        self.progress_in_phase += max(0, progress_delta)

        if self.cycles_in_phase >= self.max_stale_cycles and self.progress_in_phase == 0:
            if self.current_phase == "navigate":
                return "FORCE_PIVOT: navigate spent 2+ cycles with 0 action progress; switch to 'mine' or 'build' now."
            if self.current_phase == "mine":
                return "FORCE_PIVOT: mine spent 2+ cycles with 0 hits; switch target, adjust pitch/distance, or pivot to 'build'."
            if self.current_phase == "build":
                return "FORCE_PIVOT: build spent 2+ cycles with 0 placements; switch hotbar slot, look down (+pitch), or move to flat ground."
            return f"FORCE_PIVOT: phase '{self.current_phase}' stalled for {self.cycles_in_phase} cycles; change strategy immediately."
        return None

    def stale_streak(self) -> int:
        streak = 0
        for out in reversed(self.recent_outcomes):
            if out.succeeded:
                break
            streak += 1
        return streak

    def summary(self) -> str:
        ok = sum(1 for o in self.recent_outcomes if o.succeeded)
        tot = len(self.recent_outcomes)
        return f"phase={self.current_phase}({self.cycles_in_phase}c,{self.progress_in_phase}p) | recent_ok={ok}/{tot}"


@dataclass
class UniversalCircuitBreaker:
    """Domain-agnostic zero-diff repeat & A<->B oscillation circuit breaker across all regimes."""

    max_zero_diff_repeats: int = 2
    history: Deque[tuple] = field(default_factory=lambda: deque(maxlen=10))  # (sig, succeeded, state_hash)
    locked_actions: set[str] = field(default_factory=set)

    @staticmethod
    def make_signature(action: str, target: str = "") -> str:
        a = (action or "").strip().lower()
        t = (target or "").strip().lower()[:32]
        return f"{a}|{t}" if t else a

    def record(self, action: str, target: str = "", succeeded: bool = True, state_hash: str = "") -> Optional[str]:
        """Record an action outcome; returns a breaker alert string if a loop/oscillation tripped."""
        sig = self.make_signature(action, target)
        self.history.append((sig, bool(succeeded), state_hash))
        self.locked_actions.clear()

        # 1. Zero-diff identical repeat detection (e.g. hover_expand x2 with 0% change)
        zero_streak = 0
        for prev_sig, prev_ok, _ in reversed(self.history):
            if prev_sig == sig and not prev_ok:
                zero_streak += 1
            else:
                break
        if zero_streak >= self.max_zero_diff_repeats:
            self.locked_actions.add(sig)
            return f"BREAKER_ZERO_DIFF: '{sig}' had {zero_streak} consecutive zero-effect attempts — locked out; switch channel or strategy."

        # 2. A <-> B oscillation detection (e.g. zoom_in -> zoom_out -> zoom_in -> zoom_out)
        if len(self.history) >= 4:
            s4, s3, s2, s1 = [x[0] for x in list(self.history)[-4:]]
            if s4 == s2 and s3 == s1 and s4 != s3:
                self.locked_actions.add(s1)
                self.locked_actions.add(s2)
                return f"BREAKER_OSCILLATION: detected A<->B ping-pong ({s2} <-> {s1}) — both locked out; take an orthogonal action."

        return None

    def is_locked(self, action: str, target: str = "") -> bool:
        sig = self.make_signature(action, target)
        base = (action or "").strip().lower()
        return sig in self.locked_actions or base in self.locked_actions

