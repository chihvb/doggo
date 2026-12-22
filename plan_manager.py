"""Long-horizon Plan Manager, Sequential Action Queue, Pre-Action Step Verifier, and Action Deduplicator."""

from __future__ import annotations

import re
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from schemas import ScreenSnapshot


def _norm_unicode(text: str) -> str:
    tokens = re.findall(r"[^\W_]+", (text or "").lower(), re.UNICODE)
    return " ".join(tokens)


class PlanStep(BaseModel):
    step_id: int = Field(..., ge=1)
    title: str = Field(..., description="Short description of what this step accomplishes")
    action_hint: str = Field(default="", description="Expected tool, e.g. click_ui, browser_click_dom, type_text")
    target_label: str = Field(default="", description="Expected UIA or DOM label to verify before acting")
    precondition: str = Field(default="", description="Screen/window state expected before this step runs")
    verification: str = Field(default="", description="How to confirm this step succeeded")
    status: str = Field(default="pending")  # pending | in_progress | completed | skipped | failed | cancelled
    note: str = ""


class ExecutionPlan(BaseModel):
    plan_id: str
    goal: str
    steps: List[PlanStep] = Field(default_factory=list)
    current_index: int = 0
    paused: bool = False
    cancelled: bool = False
    created_at: str = ""
    updated_at: str = ""


class QueuedAction(BaseModel):
    tool_name: str
    args: Dict[str, Any] = Field(default_factory=dict)
    step_id: Optional[int] = None
    expected_label: str = ""


class ActionDeduplicator:
    """Prevents duplicate back-to-back executions of the exact same action on an unchanged screen."""

    EXEMPT_ACTIONS = {"scroll", "wait", "done", "ask_user", "move"}
    SPATIAL_ACTIONS = {"click", "double_click", "right_click", "drag"}

    def __init__(self, window_sec: float = 2.8) -> None:
        self.window_sec = window_sec
        # (action, key, dom_hash, x_norm_rounded, y_norm_rounded, ts)
        self._recent: Deque[Tuple[str, str, str, Optional[int], Optional[int], float]] = deque(maxlen=16)

    @staticmethod
    def _make_key(action: str, target_label: str, extra: str = "") -> str:
        return f"{action.lower()}|{_norm_unicode(target_label)}|{_norm_unicode(extra)}"

    @staticmethod
    def _round_xy(x_norm: Optional[int], y_norm: Optional[int]) -> Tuple[Optional[int], Optional[int]]:
        if x_norm is None or y_norm is None:
            return None, None
        return (x_norm // 10) * 10, (y_norm // 10) * 10

    def check_duplicate(
        self,
        action: str,
        target_label: str,
        dom_hash: str,
        extra: str = "",
        x_norm: Optional[int] = None,
        y_norm: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Optional[str]:
        if action.lower() in self.EXEMPT_ACTIONS:
            return None
        ts = now if now is not None else time.monotonic()
        key = self._make_key(action, target_label, extra)
        rx, ry = self._round_xy(x_norm, y_norm)
        for prev_action, prev_key, prev_hash, prev_rx, prev_ry, prev_ts in reversed(self._recent):
            if ts - prev_ts > self.window_sec:
                break
            if prev_key == key and prev_hash == dom_hash:
                # For spatial actions, also require coordinates to match (rounded to nearest 10)
                if action.lower() in self.SPATIAL_ACTIONS:
                    if prev_rx != rx or prev_ry != ry:
                        continue
                return (
                    f"Duplicate {action}('{target_label}') suppressed: identical action already ran "
                    f"{ts - prev_ts:.1f}s ago on the same unchanged screen state."
                )
        return None

    def record(
        self,
        action: str,
        target_label: str,
        dom_hash: str,
        extra: str = "",
        x_norm: Optional[int] = None,
        y_norm: Optional[int] = None,
        now: Optional[float] = None,
    ) -> None:
        if action.lower() in self.EXEMPT_ACTIONS:
            return
        ts = now if now is not None else time.monotonic()
        key = self._make_key(action, target_label, extra)
        rx, ry = self._round_xy(x_norm, y_norm)
        self._recent.append((action.lower(), key, dom_hash, rx, ry, ts))

    def clear(self) -> None:
        self._recent.clear()


class PlanManager:
    """Manages a live, modifiable long-horizon plan + FIFO action queue with pre-action verification."""

    def __init__(self) -> None:
        self.plan: Optional[ExecutionPlan] = None
        self.queue: Deque[QueuedAction] = deque()

    def create_plan(self, goal: str, raw_steps: List[Dict[str, Any]]) -> ExecutionPlan:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        steps: List[PlanStep] = []
        for idx, item in enumerate(raw_steps, start=1):
            if isinstance(item, str):
                steps.append(PlanStep(step_id=idx, title=item.strip(), status="in_progress" if idx == 1 else "pending"))
            elif isinstance(item, dict):
                steps.append(
                    PlanStep(
                        step_id=idx,
                        title=str(item.get("title") or item.get("intent") or f"Step {idx}").strip(),
                        action_hint=str(item.get("action_hint") or "").strip(),
                        target_label=str(item.get("target_label") or item.get("target_control_hint") or "").strip(),
                        precondition=str(item.get("precondition") or "").strip(),
                        verification=str(item.get("verification") or item.get("verification_check") or "").strip(),
                        status="in_progress" if idx == 1 else "pending",
                    )
                )
        self.queue.clear()
        self.plan = ExecutionPlan(
            plan_id=f"plan_{int(time.time())}",
            goal=goal.strip() or "Multi-step task",
            steps=steps,
            current_index=0,
            paused=False,
            cancelled=False,
            created_at=now,
            updated_at=now,
        )
        return self.plan

    def current_step(self) -> Optional[PlanStep]:
        if self.plan is None or self.plan.cancelled:
            return None
        for idx, st in enumerate(self.plan.steps):
            if st.status in {"in_progress", "pending"}:
                self.plan.current_index = idx
                if st.status == "pending":
                    st.status = "in_progress"
                return st
        return None

    def mark_current_step(self, status: str = "completed", note: str = "") -> Optional[PlanStep]:
        st = self.current_step()
        if st is None or self.plan is None:
            return None
        st.status = status
        if note:
            st.note = note[:120]
        self.plan.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        # Advance to next pending step
        return self.current_step()

    def update_plan(
        self,
        operation: str,
        step_id: Optional[int] = None,
        new_title: str = "",
        raw_steps: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[bool, str]:
        if self.plan is None or self.plan.cancelled:
            return False, "No active plan to modify. Call create_plan first."

        op = (operation or "").strip().lower()
        now = time.strftime("%Y-%m-%d %H:%M:%S")

        if op == "pause":
            self.plan.paused = True
            self.plan.updated_at = now
            return True, f"Paused plan '{self.plan.goal}'."

        if op == "resume":
            self.plan.paused = False
            self.plan.updated_at = now
            return True, f"Resumed plan '{self.plan.goal}'."

        if op == "skip_step":
            target_id = step_id or (self.current_step().step_id if self.current_step() else None)
            for st in self.plan.steps:
                if st.step_id == target_id and st.status in {"pending", "in_progress"}:
                    st.status = "skipped"
                    st.note = "Skipped by update_plan"
                    self.plan.updated_at = now
                    nxt = self.current_step()
                    return True, f"Skipped step {target_id}. Next: {nxt.title if nxt else 'Plan complete'}."
            return False, f"Step {target_id} not found or already completed."

        if op == "complete_step":
            target_id = step_id or (self.current_step().step_id if self.current_step() else None)
            for st in self.plan.steps:
                if st.step_id == target_id:
                    st.status = "completed"
                    self.plan.updated_at = now
                    nxt = self.current_step()
                    return True, f"Marked step {target_id} completed. Next: {nxt.title if nxt else 'Plan complete'}."
            return False, f"Step {target_id} not found."

        if op == "modify_step" and step_id is not None and new_title.strip():
            for st in self.plan.steps:
                if st.step_id == step_id:
                    st.title = new_title.strip()
                    self.plan.updated_at = now
                    return True, f"Updated step {step_id} -> '{st.title}'."
            return False, f"Step {step_id} not found."

        if op == "append_steps" and raw_steps:
            next_id = max((s.step_id for s in self.plan.steps), default=0) + 1
            for item in raw_steps:
                title = item if isinstance(item, str) else str(item.get("title") or f"Step {next_id}")
                self.plan.steps.append(
                    PlanStep(
                        step_id=next_id,
                        title=title.strip(),
                        action_hint="" if isinstance(item, str) else str(item.get("action_hint") or ""),
                        target_label="" if isinstance(item, str) else str(item.get("target_label") or ""),
                        verification="" if isinstance(item, str) else str(item.get("verification") or ""),
                        status="pending",
                    )
                )
                next_id += 1
            self.plan.updated_at = now
            return True, f"Appended {len(raw_steps)} step(s) to plan '{self.plan.goal}'."

        if op == "replace_remaining" and raw_steps:
            kept = [s for s in self.plan.steps if s.status in {"completed", "skipped"}]
            next_id = len(kept) + 1
            for i, item in enumerate(raw_steps):
                title = item if isinstance(item, str) else str(item.get("title") or f"Step {next_id}")
                kept.append(
                    PlanStep(
                        step_id=next_id,
                        title=title.strip(),
                        action_hint="" if isinstance(item, str) else str(item.get("action_hint") or ""),
                        target_label="" if isinstance(item, str) else str(item.get("target_label") or ""),
                        verification="" if isinstance(item, str) else str(item.get("verification") or ""),
                        status="in_progress" if i == 0 else "pending",
                    )
                )
                next_id += 1
            self.plan.steps = kept
            self.queue.clear()
            self.plan.updated_at = now
            return True, f"Replaced remaining plan with {len(raw_steps)} new step(s)."

        return False, f"Unsupported or incomplete update_plan operation: '{operation}'."

    def cancel_plan(self, reason: str = "Cancelled by user") -> str:
        self.queue.clear()
        if self.plan is None:
            return "No active plan."
        for st in self.plan.steps:
            if st.status in {"pending", "in_progress"}:
                st.status = "cancelled"
        self.plan.cancelled = True
        self.plan.paused = False
        self.plan.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return f"Cancelled plan '{self.plan.goal}' ({reason}) and cleared action queue."

    def enqueue_actions(self, actions: List[Dict[str, Any]]) -> int:
        added = 0
        for item in actions:
            if not isinstance(item, dict) or not item.get("tool_name"):
                continue
            self.queue.append(
                QueuedAction(
                    tool_name=str(item["tool_name"]).strip(),
                    args=dict(item.get("args") or {}),
                    step_id=int(item["step_id"]) if item.get("step_id") is not None else None,
                    expected_label=str(item.get("expected_label") or item.get("args", {}).get("label", "")).strip(),
                )
            )
            added += 1
        return added

    def verify_step_against_snapshot(self, snapshot: Optional[ScreenSnapshot]) -> Dict[str, Any]:
        """Pre-action verification: check which step we are on and whether its expected target is visible right now."""
        if self.plan is None or self.plan.cancelled:
            return {"has_plan": False, "status": "NO_ACTIVE_PLAN"}

        cur = self.current_step()
        done_ids = [s.step_id for s in self.plan.steps if s.status == "completed"]
        total = len(self.plan.steps)
        if cur is None:
            return {
                "has_plan": True,
                "goal": self.plan.goal,
                "status": "ALL_STEPS_COMPLETE",
                "completed_steps": done_ids,
                "total_steps": total,
                "queued_actions": len(self.queue),
            }

        target_visible = False
        matched_control = ""
        if snapshot is not None and cur.target_label:
            needle = _norm_unicode(cur.target_label)
            if needle:
                for de in snapshot.dom_elements:
                    cand = _norm_unicode(f"{de.name} {de.placeholder}")
                    if cand and (needle in cand or cand in needle):
                        target_visible = True
                        matched_control = f"[DOM #{de.dom_id}] {de.name}"
                        break
                if not target_visible:
                    for el in snapshot.elements:
                        cand = _norm_unicode(el.name)
                        if cand and (needle == cand or (needle in cand and len(needle) / max(1, len(cand)) >= 0.45)):
                            target_visible = True
                            matched_control = f"[{el.id}] {el.name}"
                            break

        return {
            "has_plan": True,
            "goal": self.plan.goal,
            "paused": self.plan.paused,
            "current_step_id": cur.step_id,
            "current_step_title": cur.title,
            "total_steps": total,
            "completed_steps": done_ids,
            "target_label": cur.target_label,
            "target_visible_now": target_visible if cur.target_label else None,
            "matched_control": matched_control,
            "queued_actions": len(self.queue),
        }

    def format_compact_banner(self, snapshot: Optional[ScreenSnapshot] = None) -> str:
        """Compact 2-4 line plan status header injected into tool responses so Gemini always knows its step."""
        if self.plan is None or self.plan.cancelled:
            return ""
        v = self.verify_step_against_snapshot(snapshot)
        if v.get("status") == "ALL_STEPS_COMPLETE":
            return f"PLAN STATUS: '{self.plan.goal}' — ALL {v['total_steps']} steps completed. Call mark_done."
        paused_tag = " [PAUSED]" if self.plan.paused else ""
        vis_tag = ""
        if v.get("target_label"):
            vis_tag = (
                f" | Target '{v['target_label']}' VISIBLE ({v['matched_control']})"
                if v.get("target_visible_now")
                else f" | Target '{v['target_label']}' NOT currently visible"
            )
        lines = [
            f"PLAN STATUS{paused_tag}: Step {v['current_step_id']}/{v['total_steps']} -> {v['current_step_title']}{vis_tag}"
        ]
        for st in self.plan.steps:
            mark = {"completed": "✓", "in_progress": "▶", "skipped": "–", "failed": "✗"}.get(st.status, "○")
            lines.append(f"  {mark} {st.step_id}. {st.title}")
        return "\n".join(lines[:8])

    def short_ui_summary(self) -> str:
        if self.plan is None or self.plan.cancelled:
            return ""
        cur = self.current_step()
        if cur is None:
            return f"Plan done ({len(self.plan.steps)}/{len(self.plan.steps)})"
        prefix = "PAUSED " if self.plan.paused else ""
        return f"{prefix}Step {cur.step_id}/{len(self.plan.steps)}: {cur.title[:36]}"
