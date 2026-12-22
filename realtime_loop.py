"""v16 Tier 1/2: Pipelined Continuous Autonomous Controller powered by gemini-decision-2 + 60 Hz Motor Daemon."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from cognitive_priors import REGIME_CONTINUOUS_CONTROL, format_regime_brief
from decision2_client import Decision2Client, Game3DDecision
from general_critic import ActionOutcome, ControlPhysics, PhaseBudgetTracker
from motor_controller import ContinuousMotorDaemon, MotorCommand
from pydantic import BaseModel, Field
from spatiotemporal import SpatioTemporalContext

logger = logging.getLogger(__name__)


class StrategicManagerUpdate(BaseModel):
    """Background Strategic Manager output steering the 60Hz Decision 2 Worker across long-horizon milestones."""

    observed_state: str = Field(default="", description="Objective 1-sentence observation of what is visibly on screen right now.")
    subgoal_completed: bool = Field(default=False, description="True ONLY if the current sub-goal is visibly achieved.")
    completed_milestone: str = Field(default="", description="Short milestone label if subgoal_completed=True.")
    next_subgoal: str = Field(default="", description="Concrete next 15-second tactical sub-goal for the 60Hz Worker.")
    steering_hint: str = Field(default="", description="Crisp immediate action cue for the Worker (e.g. 'Select slot 3 planks and build a 4-block wall').")
    tactical_mode: str = Field(default="navigate", description="One of: 'navigate' (explore/climb), 'mine' (break trees/dirt/obstacles), 'build' (stop, aim down at ground/wall, place blocks).")
    desired_hotbar_slot: int = Field(default=0, description="Hotbar slot 1-9 to switch to right now (e.g. 1=stone, 2=dirt, 3=planks, 4=cobble, 7=wood), or 0 to keep current slot.")
    overall_goal_done: bool = Field(default=False, description="True ONLY if the ENTIRE overarching goal/game is unmistakably finished (False for open-ended/infinite play).")
    run_skill: str = Field(default="", description="Name of a SKILL from the list to run now (the Worker pauses until it reports back), or '' for none.")
    skill_args: str = Field(default="", description="Arguments for run_skill, as the skill list describes, or ''.")


@dataclass
class OnlineRewardCritic:
    """Zero-overhead (<1ms) online reward & crosshair-verification critic for 3D play."""

    window_rewards: Deque[float] = field(default_factory=lambda: deque(maxlen=16))
    click_outcomes: Deque[bool] = field(default_factory=lambda: deque(maxlen=10))
    pending_click_verify: bool = False
    pending_click_kind: str = ""
    last_yaw_dx: int = 0
    oscillation_count: int = 0
    mine_hits: int = 0
    build_hits: int = 0
    total_score: float = 0.0
    last_advice: str = ""

    def evaluate_tick(
        self,
        motion: float,
        center_diff: float,
        held_keys: List[str],
        next_dec: Optional[Game3DDecision] = None,
    ) -> float:
        """Compute immediate reward from observed motion/crosshair-diff and update rolling advice."""
        reward = 0.0
        moving = any(k in held_keys for k in ("w", "s", "a", "d"))

        # 1. Verify whether previous tick's mine/place click actually changed the crosshair target
        if self.pending_click_verify:
            hit = center_diff >= 0.028
            self.click_outcomes.append(hit)
            if hit:
                if self.pending_click_kind == "place_right_click":
                    self.build_hits += 1
                else:
                    self.mine_hits += 1
            reward += 1.0 if hit else -0.45
            self.pending_click_verify = False

        # 2. Navigation reward calibrated to human baseline (10th pct unblocked motion = 0.035)
        if moving:
            if motion >= 0.035:
                reward += 0.6
            elif motion < 0.010:
                reward -= 0.8

        # 3. Anti-oscillation & next-action registration
        if next_dec is not None:
            if self.last_yaw_dx != 0 and next_dec.yaw_dx != 0 and (self.last_yaw_dx * next_dec.yaw_dx) <= -4000:
                self.oscillation_count += 1
                reward -= 0.5
            else:
                self.oscillation_count = max(0, self.oscillation_count - 1)
            self.last_yaw_dx = int(next_dec.yaw_dx)

            if next_dec.primary_action in ("attack_tap", "mine_burst", "place_right_click", "mine_hold"):
                self.pending_click_verify = True
                self.pending_click_kind = next_dec.primary_action

        self.window_rewards.append(reward)
        self.total_score += reward
        self.last_advice = self._build_advice()
        return reward

    def _build_advice(self) -> str:
        tips: List[str] = []
        if len(self.click_outcomes) >= 3:
            hits = sum(1 for ok in self.click_outcomes if ok)
            if hits == 0:
                tips.append("clicks missing target: stop walking, step closer or adjust pitch")
            elif hits / len(self.click_outcomes) < 0.35:
                tips.append("low click hit-rate: aim crosshair directly on block before clicking")
        if self.oscillation_count >= 2:
            tips.append("stop yaw ping-ponging left/right; pick one direction and commit")
        avg_r = self.avg_reward()
        if avg_r <= -0.35 and not tips:
            tips.append("negative progress: break blocking block or turn 120+ deg to new path")
        return "; ".join(tips) if tips else "good progress"

    def avg_reward(self) -> float:
        return sum(self.window_rewards) / len(self.window_rewards) if self.window_rewards else 0.0

    def summary(self) -> str:
        hits = sum(1 for ok in self.click_outcomes if ok)
        total_c = len(self.click_outcomes)
        return (
            f"avg_r={self.avg_reward():+.2f} | total={self.total_score:+.1f} "
            f"| clicks={hits}/{total_c} hit (mine={self.mine_hits}, build={self.build_hits}) "
            f"| osc={self.oscillation_count} | advice={self.last_advice}"
        )


@dataclass
class WorldMemory:
    """Compact rolling state for long-horizon (10-60+ min) autonomous runs without context bloat."""

    goal: str = ""
    current_subgoal: str = ""
    tactical_mode: str = "navigate"  # navigate | mine | build
    active_hotbar_slot: int = 1
    mode: str = "realtime_3d"  # realtime_3d | desktop_auto
    steering_hints: Deque[str] = field(default_factory=lambda: deque(maxlen=4))
    recent_actions: Deque[str] = field(default_factory=lambda: deque(maxlen=6))
    milestones: List[str] = field(default_factory=list)
    ticks: int = 0
    manager_cycles: int = 0
    stuck_streak: int = 0
    avg_latency_ms: float = 0.0
    started_at: float = 0.0
    critic_summary: str = ""

    def to_prompt_dict(self, held_keys: List[str], motion_delta: float) -> Dict[str, Any]:
        out = {
            "goal": self.goal,
            "current_subgoal": self.current_subgoal or self.goal,
            "tactical_mode": self.tactical_mode,
            "active_hotbar_slot": self.active_hotbar_slot,
            "steering_hints": list(self.steering_hints),
            "milestones_done": self.milestones[-5:],
            "recent_actions": list(self.recent_actions),
            "held_keys": held_keys,
            "visual_motion": round(motion_delta, 4),
            "stuck_streak": self.stuck_streak,
            "tick": self.ticks,
        }
        if self.critic_summary:
            out["critic"] = self.critic_summary
        return out


def game3d_decision_to_motor(dec: Game3DDecision) -> MotorCommand:
    """Translate a Gemini Decision 2 3D tick into a smooth continuous MotorCommand."""
    holds: set[str] = set()
    taps: list[str] = []

    if dec.move == "forward":
        holds.add("w")
    elif dec.move == "forward_sprint":
        holds.update({"w", "ctrl"})
    elif dec.move == "backward":
        holds.add("s")
    elif dec.move == "strafe_left":
        holds.add("a")
    elif dec.move == "strafe_right":
        holds.add("d")

    if dec.jump:
        taps.append("space")

    if dec.hotbar.startswith("slot_"):
        slot_num = dec.hotbar.split("_", 1)[1]
        if slot_num.isdigit():
            taps.append(slot_num)

    return MotorCommand(
        hold_keys=holds,
        tap_keys=taps,
        look_dx=dec.yaw_dx,
        look_dy=dec.pitch_dy,
        look_duration_ms=140,
        left_hold=(dec.primary_action == "mine_hold"),
        left_click=(dec.primary_action == "attack_tap"),
        right_click=(dec.primary_action == "place_right_click"),
        left_burst=(2 if dec.primary_action == "mine_burst" else 0),
    )


class RealtimeAutonomousController:
    """Runs a continuous, pipelined Gemini Decision 2 + 60 Hz Motor Daemon loop.

    - Live voice steering: Gemini 4 Live can call steer(hint) at any time without pausing.
    - Instant safety: stops & releases all keys in <5ms on human takeover, Escx2, or stop().
    - Local reflex unstuck: if visual motion stays ~0 while holding W, auto-jumps & turns.
    """

    def __init__(
        self,
        bridge: Any,
        decision2: Decision2Client,
        motor: ContinuousMotorDaemon,
        human_guard: Any = None,
        on_status: Optional[Callable[[str], None]] = None,
        interface_mapper: Any = None,
        manager_api_key: str = "",
        manager_models: tuple[str, ...] = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-4-helium"),
        manager_interval_sec: float = 15.0,
        game_skills: Any = None,
        manager_api_keys: Sequence[str] = (),
        is_paused: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.bridge = bridge
        self.decision2 = decision2
        self.motor = motor
        self.human_guard = human_guard
        self.on_status = on_status
        self.interface_mapper = interface_mapper
        self.manager_api_key = (manager_api_key or getattr(decision2, "api_key", "") or "").strip()
        from gemini_keys import KeyRing

        # every Gemini key given: a model goes on with the next key when one key's daily quota for it is spent
        self._mgr_ring = KeyRing([self.manager_api_key] + list(manager_api_keys or ()),
                                 http_options={"api_version": "v1beta", "timeout": 20000})
        self.manager_models = manager_models
        self.manager_interval_sec = max(5.0, float(manager_interval_sec))
        # Precise motor routines for this game (minecraft_skills.ClassicSkills): the manager picks one, it runs while
        # the per-frame Worker waits, and its report goes back to the manager.
        self.game_skills = game_skills
        # Asked before every tick: while it says yes the hands stay off, then the game goes on. Without it, a person
        # taking the mouse ends the run (the exam).
        self.is_paused = is_paused
        self.skill_idle = threading.Event()  # set when no skill thread is running (a cancelled run leaves one finishing)
        self.skill_idle.set()
        self.last_stop_reason = ""
        self._skill_running = False
        self._skill_log: List[str] = []
        self._mgr_failures = 0
        self._force_manager = False

        self.memory = WorldMemory()
        self.critic = OnlineRewardCritic()
        self.physics = ControlPhysics()
        self.phase_tracker = PhaseBudgetTracker()
        self.spatiotemporal = SpatioTemporalContext()
        self._pivot_directive: str = ""
        self._unpause_attempts: int = 0
        self._task: Optional[asyncio.Task] = None
        self._manager_task: Optional[asyncio.Task] = None
        self._last_manager_at: float = 0.0
        self._genai_client: Any = None
        self._exhausted_mgr: set[str] = set()
        self._mgr_cooldown_until: Dict[str, float] = {}
        self._stop_event = asyncio.Event()
        self._prev_thumb: Optional[np.ndarray] = None
        self._prev_jpeg: Optional[bytes] = None
        self._last_center_diff: Optional[float] = None
        self._unstuck_phase: int = 0
        self._target_window_title: str = ""
        self._focus_paused_logged: bool = False

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, goal: str, mode: str = "realtime_3d", max_minutes: float = 30.0) -> Dict[str, Any]:
        if self.is_running:
            self.memory.goal = goal.strip() or self.memory.goal
            self.steer(f"New goal: {goal}")
            return {"status": "UPDATED_RUNNING_AUTONOMOUS_MODE", "goal": goal, "mode": self.memory.mode}
        self._stop_event.clear()
        self._prev_thumb = None
        self._prev_jpeg = None
        self._last_manager_at = 0.0
        self._focus_paused_logged = False
        self.last_stop_reason = ""
        # Nothing of the last task: not its skill results, not "the last skill reached its goal", not its used-up tries.
        self._skill_log = []
        self._fallback_runs = {}
        self._mgr_failures = 0
        self._manager_down = False
        self._force_manager = False
        self._skill_running = False
        if self.game_skills is not None:
            self.game_skills.last_ok = False
        self._target_window_title = self._read_fg_title()
        self.spatiotemporal.reset(budget_sec=max(10.0, float(max_minutes) * 60.0))
        self.memory = WorldMemory(
            goal=goal.strip(),
            current_subgoal=goal.strip(),
            mode=mode if mode in {"realtime_3d", "desktop_auto", "adaptive"} else "realtime_3d",
            started_at=time.monotonic(),
        )
        self.motor.start()
        if self.human_guard is not None:
            try:
                self.human_guard.set_watching(True)
            except Exception:
                pass
        self._task = asyncio.create_task(self._run_loop(max_seconds=max(10.0, float(max_minutes) * 60.0)))
        self._emit(f"Autonomous ({self.memory.mode}): {self.memory.goal[:40]}")
        return {
            "status": "AUTONOMOUS_STARTED",
            "mode": self.memory.mode,
            "goal": self.memory.goal,
            "engine": "gemini-decision-2 + 60Hz MotorDaemon",
        }

    def steer(self, instruction: str) -> Dict[str, Any]:
        text = (instruction or "").strip()
        if not text:
            return {"status": "IGNORED"}
        self.memory.steering_hints.append(text)
        self.memory.stuck_streak = 0
        self._last_manager_at = 0.0  # the planner looks at it now, not at its next turn
        self._force_manager = self.game_skills is not None
        self._emit(f"Steering: {text[:40]}")
        return {"status": "STEERING_APPLIED", "hint": text, "ticks": self.memory.ticks}

    def stop(self, reason: str = "Stopped") -> Dict[str, Any]:
        self._stop_event.set()
        self.last_stop_reason = reason
        self.motor.emergency_stop()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        if self._manager_task is not None and not self._manager_task.done():
            self._manager_task.cancel()
        self.motor.stop()
        summary = {
            "status": "AUTONOMOUS_STOPPED",
            "reason": reason,
            "ticks": self.memory.ticks,
            "manager_cycles": self.memory.manager_cycles,
            "current_subgoal": self.memory.current_subgoal,
            "avg_latency_ms": round(self.memory.avg_latency_ms, 1),
            "milestones": list(self.memory.milestones[-8:]),
        }
        self._emit(f"Autonomous stopped ({self.memory.ticks} ticks)")
        return summary

    def _query_manager_sync(self, jpeg_bytes: bytes) -> Optional[StrategicManagerUpdate]:
        """Run one structured Strategic Manager planning call off the event loop."""
        if not self.manager_api_key or not jpeg_bytes:
            return None
        try:
            from google import genai
            from google.genai import types

            if self._genai_client is None:
                self._genai_client = genai.Client(
                    api_key=self.manager_api_key,
                    http_options={"api_version": "v1beta", "timeout": 20000},
                )
            ctrl_brief = format_regime_brief(REGIME_CONTINUOUS_CONTROL, goal=self.memory.goal, max_regime_rules=3)
            prompt = (
                "You are the Strategic Manager guiding a fast 60Hz reactive 3D/continuous Worker.\n"
                f"{ctrl_brief}\n\n"
                f"OVERARCHING_GOAL: {self.memory.goal}\n"
                f"CURRENT_SUBGOAL: {self.memory.current_subgoal} (mode={self.memory.tactical_mode}, hotbar={self.memory.active_hotbar_slot})\n"
                f"COMPLETED_MILESTONES: {self.memory.milestones[-6:] or ['(none yet)']}\n"
                f"RECENT_WORKER_ACTIONS: {list(self.memory.recent_actions)}\n"
                f"REWARD_CRITIC: {self.memory.critic_summary or 'n/a'}\n"
                f"CONTROL_PHYSICS: {self.physics.to_prompt_dict()}\n"
                f"SPATIOTEMPORAL_3D: {self.spatiotemporal.to_prompt_dict(mode='3d')}\n"
                f"PHASE_BUDGET: {self.phase_tracker.summary()}"
                + (f" | {self._pivot_directive}" if self._pivot_directive else "")
                + "\n"
                f"MANAGER_CYCLE: {self.memory.manager_cycles + 1} | TICKS: {self.memory.ticks} | STUCK_STREAK: {self.memory.stuck_streak}\n"
                + self._skills_block()
                + "\n"
                "Inspect the live screenshot honestly:\n"
                "1. Describe what is visibly happening (`observed_state`).\n"
                "2. Set `subgoal_completed=true` ONLY if the current sub-goal is visibly done, and name `completed_milestone`.\n"
                "3. Choose `tactical_mode` ('navigate', 'mine', or 'build') and `desired_hotbar_slot` (1=stone, 2=dirt, 3=planks, 4=cobble, 7=wood, 0=keep). "
                "IMPORTANT: Do NOT stay in 'navigate' forever! If mine=0 or build=0 after 2 cycles, or you are near grass/trees/flat ground, "
                "switch to 'mine' (clear leaves/wood/dirt) or 'build' (switch to slot 3 planks or 1 stone, stop, look DOWN at ground, and place blocks!).\n"
                "4. Pick the concrete next 15-second `next_subgoal` and crisp `steering_hint`.\n"
                "5. Set `overall_goal_done=true` ONLY if the ENTIRE game/overarching goal is unmistakably finished (keep False for infinite/open-ended play)."
                + (
                    "\n6. SKILLS do precise multi-step work far better than the Worker. When one fits the next part of the goal, set "
                    "`run_skill` (and `skill_args`). Read SKILL_RESULTS: a skill that reported success and a screen that agrees means "
                    "that part is done; if it failed, fix the cause it names (or run another skill) instead of repeating it unchanged."
                    if self.game_skills is not None else ""
                )
            )
            now_m = time.monotonic()
            from gemini_keys import is_daily_quota, load_quota, quota_reset_time, save_quota

            ring = self._mgr_ring
            spent = load_quota()  # shared with the planner: a spent (model, key) is skipped by every run until its reset
            slots_mgr = [(m, i) for m in self.manager_models if m and m not in self._exhausted_mgr for i in ring.usable(m, spent)]
            ready_mgr = [(m, i) for m, i in slots_mgr if self._mgr_cooldown_until.get(ring.slot(m, i), 0.0) <= now_m]
            if not ready_mgr and slots_mgr:
                ready_mgr = [min(slots_mgr, key=lambda mi: self._mgr_cooldown_until.get(ring.slot(*mi), 0.0))]
            for model_name, key_i in ready_mgr:
                slot = ring.slot(model_name, key_i)
                if self._mgr_cooldown_until.get(slot, 0.0) > time.monotonic() and len(ready_mgr) > 1:
                    continue  # paused by an earlier failure in this round (an overload pauses the model on every key)
                try:
                    kw: Dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": StrategicManagerUpdate,
                        "temperature": 0.2,
                    }
                    if "lite" not in model_name.lower():
                        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    client = self._genai_client if key_i == 0 else ring.client(
                        key_i, make=lambda key: genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": 20000}))
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"), prompt],
                        config=types.GenerateContentConfig(**kw),
                    )
                    if resp.text:
                        return StrategicManagerUpdate.model_validate_json(resp.text)
                except Exception as exc:
                    err_s = str(exc).lower()
                    if any(k in err_s for k in ("404", "not_found")):
                        self._exhausted_mgr.add(model_name)
                    elif is_daily_quota(err_s):
                        save_quota(ring.note(model_name, key_i), quota_reset_time(str(exc)))  # the next key goes on
                    elif "quota" in err_s or "429" in err_s or "resource_exhausted" in err_s:
                        self._mgr_cooldown_until[slot] = time.monotonic() + 60.0  # this key's per-minute limit
                    elif any(k in err_s for k in ("503", "504", "deadline", "timeout", "timed out")):
                        for j in range(max(1, len(ring))):  # the model is overloaded, whatever the key
                            self._mgr_cooldown_until[ring.slot(model_name, j)] = time.monotonic() + 18.0
                    logger.debug("StrategicManager %s failed: %s", model_name, exc)
        except Exception as exc:
            logger.debug("StrategicManager skipped: %s", exc)
        return None

    def _maybe_launch_manager(self, jpeg_bytes: bytes, force: bool = False) -> None:
        if not self.manager_api_key or not jpeg_bytes:
            return
        if self._manager_task is not None and not self._manager_task.done():
            return
        now = time.monotonic()
        if not force and self._last_manager_at > 0 and (now - self._last_manager_at) < self.manager_interval_sec:
            return
        # Run first manager cycle after ~3 ticks so we have an initial in-world frame
        if not force and self._last_manager_at == 0.0 and self.memory.ticks < 3:
            return
        self._last_manager_at = now
        self._manager_task = asyncio.create_task(self._run_manager_cycle(jpeg_bytes))

    def _skills_block(self) -> str:
        if self.game_skills is None:
            return ""
        lines = ["SKILLS (set run_skill to use one):"] + [f"- {k}: {v}" for k, v in self.game_skills.CATALOG.items()]
        lines.append("SKILL_RESULTS: " + (" | ".join(self._skill_log[-4:]) or "(none run yet)"))
        return "\n".join(lines) + "\n"

    async def _run_skill(self, name: str, args: str) -> None:
        """Run one of the game's skills while the Worker waits, then ask the manager again at once."""
        self._skill_running = True
        self.motor.emergency_stop()
        self._emit(f"[Skill] {name}({args})")
        try:
            skills, idle = self.game_skills, getattr(self, "skill_idle", None) or threading.Event()
            idle.clear()

            def call() -> str:
                try:
                    return skills.run(name, args)
                finally:
                    idle.set()

            result = await asyncio.to_thread(call)
        finally:
            self._skill_running = False
        self._skill_log.append(f"{name}: {result[:160]}")
        if getattr(self.game_skills, "last_ok", False) and getattr(self, "_manager_down", False):
            # The skill reached its goal while the manager models are out: the fast model checks the screen
            # instead, so a finished task ends here rather than being done twice.
            jpeg_bytes, _ = await asyncio.to_thread(self._fast_grab_frame, 640, 70)
            try:
                ok, p, ev, _ = await asyncio.to_thread(self.decision2.verify_mark_done, jpeg_bytes, self.memory.goal,
                                                       f"skill {name}: {result[:200]}", self._skill_log[-4:])
            except Exception as exc:  # noqa: BLE001
                ok, p, ev = False, 0.0, 0.0
                self._emit(f"[Skill] done check failed: {str(exc)[:80]}")
            self._emit(f"[Skill] done check: {ok} (p={p:.2f}, evidence {ev:.1f})")
            self.memory.milestones.append(f"done check after {name}: p={p:.2f} evidence {ev:.1f}")
            # The skill's own check reads the game (every block placed, feet on dry land); the screen only has to not
            # contradict it, since a close-up of planks is hard to judge from one picture.
            # Contradiction looks like p <= 0.2 with weak evidence; correct houses seen well scored p 0.31-0.44 with
            # evidence 1.4-1.7 (2026-12-22), i.e. "mostly complete" from one picture.
            if ok or p >= 0.35 or ev >= 2.0 or (p >= 0.25 and ev >= 1.4):
                self.memory.milestones.append(f"SKILL {name}: {result[:70]}")
                self.memory.milestones.append(f"DONE: {name} reached the goal (checked on screen)")
                self.motor.emergency_stop()
                self._stop_event.set()
                return
        self.memory.recent_actions.append(f"skill:{name}")
        self.memory.milestones.append(f"SKILL {name}: {result[:70]}")
        self._emit(f"[Skill] {name} -> {result[:120]}")
        self._last_manager_at = 0.0
        self._force_manager = True

    def _fallback_skill_sync(self, jpeg_bytes: bytes) -> Optional[str]:
        """When every manager model is out (quota, overload), let the fast decision model pick a skill from the
        catalogue for the goal. Each skill runs at most twice this way, so a skill that cannot finish is not looped."""
        if self.game_skills is None:
            return None
        runs: Dict[str, int] = getattr(self, "_fallback_runs", {})
        self._fallback_runs = runs
        options = {k: v for k, v in self.game_skills.CATALOG.items() if runs.get(k, 0) < 2}
        if not options:
            return None
        done = "; ".join(self._skill_log[-4:]) or "nothing yet"
        try:
            choice, conf, _ = self.decision2.select_learned_skill(
                jpeg_bytes, f"{self.memory.goal}\nSkills already run and their results: {done}", "Minecraft Classic", options)
        except Exception as exc:  # noqa: BLE001
            self._emit(f"[Skill] fallback selector failed: {str(exc)[:80]}")
            return None
        if choice and choice in options and conf >= 0.35:
            runs[choice] = runs.get(choice, 0) + 1
            return choice
        return None

    async def _run_manager_cycle(self, jpeg_bytes: bytes) -> None:
        upd = await asyncio.to_thread(self._query_manager_sync, jpeg_bytes)
        self._manager_down = upd is None
        if upd is None:
            self._mgr_failures += 1
            if self.game_skills is not None and not self._stop_event.is_set():
                pick = await asyncio.to_thread(self._fallback_skill_sync, jpeg_bytes)
                if pick:
                    self._emit(f"[Skill] manager models unavailable; the decision model picked {pick}")
                    self._mgr_failures = 0
                    await self._run_skill(pick, "")
        if upd is None or self._stop_event.is_set():
            return
        self._mgr_failures = 0
        self.memory.manager_cycles += 1
        if upd.subgoal_completed and upd.completed_milestone:
            self.memory.milestones.append(f"M{self.memory.manager_cycles}: {upd.completed_milestone[:60]}")
            self.spatiotemporal.space.record_landmark(upd.completed_milestone[:32], kind="landmark", distance_est=1.5)
        if upd.next_subgoal:
            self.memory.current_subgoal = upd.next_subgoal.strip()[:120]
        if upd.tactical_mode in ("navigate", "mine", "build"):
            self.memory.tactical_mode = upd.tactical_mode
        progress_delta = 1 if upd.subgoal_completed else 0
        pivot = self.phase_tracker.advance_cycle(new_phase=self.memory.tactical_mode, progress_delta=progress_delta)
        self._pivot_directive = pivot or ""
        if pivot:
            self._emit(f"[PhaseBudget] {pivot}")
        if 1 <= int(upd.desired_hotbar_slot or 0) <= 9 and int(upd.desired_hotbar_slot) != self.memory.active_hotbar_slot:
            slot = int(upd.desired_hotbar_slot)
            self.memory.active_hotbar_slot = slot
            self.motor.apply_command(
                MotorCommand(hold_keys=set(self.motor.current_held_keys()), tap_keys=[str(slot)])
            )
            self.memory.recent_actions.append(f"hotbar_slot({slot})")
        if upd.steering_hint:
            self.steer(upd.steering_hint)
        # Auto-recover Pointer Lock if Manager spots pause/menu overlay
        obs_low = (upd.observed_state or "").lower()
        hint_low = (upd.steering_hint or "").lower()
        if any(k in obs_low or k in hint_low for k in ("back to game", "pause menu", "game menu", "pointer lock")):
            await asyncio.to_thread(self._click_center_to_resume)
        self._emit(
            f"[Manager #{self.memory.manager_cycles}] mode={self.memory.tactical_mode} slot={self.memory.active_hotbar_slot} "
            f"| subgoal='{self.memory.current_subgoal[:40]}' | hint='{upd.steering_hint[:40]}'"
        )
        if upd.overall_goal_done:
            self.memory.milestones.append(f"DONE: {upd.observed_state[:60]}")
            self.motor.emergency_stop()
            self._emit(f"Strategic Manager confirmed overall goal complete ({self.memory.ticks} ticks)!")
            self._stop_event.set()
            return
        skill = (upd.run_skill or "").strip()
        if skill and self.game_skills is not None:
            if skill in self.game_skills.CATALOG:
                await self._run_skill(skill, (upd.skill_args or "").strip())
            else:
                self._skill_log.append(f"{skill}: no such skill; choose one from the list")

    def _click_center_to_resume(self) -> None:
        """Click the unpause / center area of the active game window to re-engage Pointer Lock."""
        try:
            rect = self.bridge.get_foreground_window_rect()
            if rect and len(rect) == 4:
                y_ratios = (self.physics.unpause_y_ratio, 0.50, 0.38)
                yr = y_ratios[self._unpause_attempts % len(y_ratios)]
                self._unpause_attempts += 1
                cx = int((rect[0] + rect[2]) / 2)
                cy = int(rect[1] + (rect[3] - rect[1]) * yr)
                sender = self.motor._get_sender()
                if sender is not None and hasattr(sender, "click_at"):
                    sender.click_at(cx, cy)
                else:
                    import ctypes
                    ctypes.windll.user32.SetCursorPos(cx, cy)
                    self.motor._send_mouse_btn(sender, "left", down=True)
                    time.sleep(0.03)
                    self.motor._send_mouse_btn(sender, "left", down=False)
                self._emit(f"Auto-clicked ({cx}, {cy}) [yr={yr:.2f}] to resume Pointer Lock / 'Back to game'.")
        except Exception as exc:
            logger.debug("Auto-resume click failed: %s", exc)

    @staticmethod
    def _read_fg_title() -> str:
        try:
            import ctypes
            u32 = ctypes.windll.user32
            hwnd = u32.GetForegroundWindow()
            if not hwnd:
                return ""
            buf = ctypes.create_unicode_buffer(256)
            u32.GetWindowTextW(hwnd, buf, 256)
            return buf.value or ""
        except Exception:
            return ""

    def _is_target_window_active(self) -> bool:
        if not self._target_window_title:
            return True
        cur = self._read_fg_title()
        if not cur:
            return True
        # Match on leading app/tab prefix (e.g. 'Minecraft Classic')
        key = self._target_window_title.split(" - ")[0].strip().lower()
        return (not key) or (key in cur.lower())

    def _emit(self, msg: str) -> None:
        logger.info("[RealtimeLoop] %s", msg)
        if self.on_status is not None:
            try:
                self.on_status(msg)
            except Exception:
                pass

    def _fast_grab_frame(self, target_w: int = 640, quality: int = 62) -> tuple[bytes, float]:
        """Lightweight ~12ms mss capture (skips UIA completely) + optical motion delta."""
        with self.bridge._mss_mod.mss() as sct:
            monitors = sct.monitors
            idx = self.bridge.monitor_index if self.bridge.monitor_index < len(monitors) else 1
            raw = sct.grab(monitors[idx])
            img = Image.frombytes("RGB", raw.size, raw.rgb)

        thumb = np.asarray(img.resize((160, 90)).convert("L"), dtype=np.float32) / 255.0
        if self._prev_thumb is None or self._prev_thumb.shape != thumb.shape:
            motion = 1.0
            self._last_center_diff = 1.0
        else:
            motion = float(np.mean(np.abs(thumb - self._prev_thumb)))
            self._last_center_diff = float(np.mean(np.abs(thumb[33:57, 60:100] - self._prev_thumb[33:57, 60:100])))
        self._prev_thumb = thumb

        w, h = img.size
        if w > target_w:
            nh = max(1, int(h * (target_w / float(w))))
            img = img.resize((target_w, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue(), motion

    async def _run_loop(self, max_seconds: float) -> None:
        deadline = time.monotonic() + max_seconds
        failures = 0  # in a row
        try:
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                if self.is_paused is not None:
                    if self.is_paused():
                        self.motor.emergency_stop()
                        t_pause = time.monotonic()
                        while self.is_paused() and not self._stop_event.is_set():
                            await asyncio.sleep(0.1)
                        held = time.monotonic() - t_pause
                        deadline += held
                        if self._stop_event.is_set():
                            break
                        # A second's hold is only the user saying something. After a longer one they have used the PC, and
                        # the game may have lost the window and the mouse.
                        if held >= 2.5 and self.game_skills is not None:
                            await asyncio.to_thread(self.skill_idle.wait, 5.0)
                            await asyncio.to_thread(self.game_skills.engage)
                            self._force_manager = True
                elif self.human_guard is not None and getattr(self.human_guard, "takeover_active", False):
                    self.motor.emergency_stop()
                    self._emit("Paused — human takeover detected.")
                    break

                # Adaptive RPM/TPM pacing so Free Tier never crashes during long runs
                cd = self.decision2.recommended_cooldown_sec()
                if cd > 0:
                    await asyncio.sleep(cd)
                    if self._stop_event.is_set():
                        break

                try:
                    t_tick = time.monotonic()
                    if self.memory.mode == "realtime_3d":
                        await self._tick_3d()
                    elif self.memory.mode == "adaptive":
                        await self._tick_adaptive()
                    else:
                        await self._tick_desktop()
                    # Deadman-neutral failsafe: if a control tick stalled >2.5s, release held inputs safely
                    if self.memory.mode in {"realtime_3d", "adaptive"} and (time.monotonic() - t_tick) > 2.5:
                        self.motor.emergency_stop()
                    failures = 0
                except Exception as tick_exc:
                    err_low = str(tick_exc).lower()
                    if any(k in err_low for k in ("429", "too_many_requests", "rate limit", "resource_exhausted", "503", "timeout")):
                        import re as _re

                        m_wait = _re.search(r"retry in (\d+(?:\.\d+)?)s", err_low)
                        wait_s = min(15.0, max(3.5, (float(m_wait.group(1)) + 0.8) if m_wait else 4.0))
                        self.motor.emergency_stop()
                        self._emit(f"Rate-limited (429) — cooling down {wait_s:.1f}s then resuming...")
                        await asyncio.sleep(wait_s)
                        continue
                    failures += 1
                    if failures >= 4:
                        raise
                    # One dropped connection or unreadable frame is no reason to end the game.
                    logger.warning("Game step failed (%s: %s); trying again.", type(tick_exc).__name__, str(tick_exc)[:120])
                    self.motor.emergency_stop()
                    await asyncio.sleep(0.5 * failures)
                    continue

                # Tiny yield so voice loop stays instant
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("RealtimeAutonomousController error: %s", exc)
            self._emit(f"Autonomous error: {exc}")
        finally:
            self.motor.emergency_stop()

    async def _tick_3d(self) -> None:
        if self._skill_running:
            await asyncio.sleep(0.1)
            return
        if self.game_skills is not None and (self.memory.manager_cycles == 0 or getattr(self, "_force_manager", False)) and self._mgr_failures < 3:
            # With skills, the manager plans before the Worker moves (and right after each skill), so the Worker
            # does not wander off (into water, off the building site) while the plan is being made.
            self._force_manager = False
            if self._manager_task is None or self._manager_task.done():
                jpeg_bytes, _ = await asyncio.to_thread(self._fast_grab_frame, 640, 62)
                self._maybe_launch_manager(jpeg_bytes, force=True)
            if self._manager_task is not None:
                await asyncio.shield(self._manager_task)
            return
        if self.game_skills is not None and getattr(self, "_manager_down", False) and getattr(self.game_skills, "last_ok", False):
            # The last skill reached its goal and no manager model is there to plan the next move: hold still rather
            # than let the Worker undo it (seen 2026-12-22: on dry land after swim_to_shore, then back into the lake).
            self.motor.emergency_stop()
            if self._manager_task is None or self._manager_task.done():
                jpeg_bytes, _ = await asyncio.to_thread(self._fast_grab_frame, 640, 62)
                self._maybe_launch_manager(jpeg_bytes)
            await asyncio.sleep(0.5)
            return
        if not self._is_target_window_active():
            self.motor.emergency_stop()
            if not self._focus_paused_logged:
                self._focus_paused_logged = True
                self._emit(f"Paused 3D input — foreground window is not '{self._target_window_title[:40]}'.")
            await asyncio.sleep(0.5)
            return
        self._focus_paused_logged = False

        jpeg_bytes, motion = await asyncio.to_thread(self._fast_grab_frame, 384, 52)
        held = self.motor.current_held_keys()

        # Local reflex unstuck: low visual motion while moving, or stuck against wall
        moving = any(k in held for k in ("w", "s", "a", "d"))
        if moving and motion < 0.010:
            self.memory.stuck_streak += 1
        elif not moving and motion < 0.004 and self.memory.ticks >= 2:
            self.memory.stuck_streak += 1
        else:
            self.memory.stuck_streak = 0

        if self.memory.stuck_streak >= 2:
            self.memory.stuck_streak = 0
            phase = self._unstuck_phase % 3
            self._unstuck_phase += 1
            if phase == 0:
                # Break blocking block right in front + hop forward
                self.memory.recent_actions.append("local_unstuck(break+jump)")
                self.motor.apply_command(
                    MotorCommand(hold_keys={"w"}, tap_keys=["space"], left_click=True, look_dx=0, look_dy=15, look_duration_ms=100)
                )
            elif phase == 1:
                # Decisive ~120 deg path-change turn + strafe/jump
                turn = 360 if (self._unstuck_phase % 2 == 0) else -360
                self.memory.recent_actions.append(f"local_unstuck(turn={turn})")
                self.motor.apply_command(
                    MotorCommand(hold_keys={"w", "d"}, tap_keys=["space"], look_dx=turn, look_duration_ms=140)
                )
            else:
                # Back up + 180 deg turnaround
                self.memory.recent_actions.append("local_unstuck(back+180)")
                self.motor.apply_command(
                    MotorCommand(hold_keys={"s"}, tap_keys=["space"], look_dx=540, look_duration_ms=160)
                )
            await asyncio.sleep(0.20)
            return

        dt_tick = self.spatiotemporal.clock.tick(state_changed=(motion >= 0.012))
        state = self.memory.to_prompt_dict(held, motion)
        state["spatiotemporal"] = self.spatiotemporal.to_prompt_dict(mode="3d", include_wall_clock=False)
        dec = await asyncio.to_thread(
            self.decision2.decide_3d_game_tick,
            jpeg_bytes,
            state,
            None,
            "low",
        )
        self._prev_jpeg = jpeg_bytes
        self.spatiotemporal.space.integrate_3d_step(
            held_keys=held,
            yaw_dx=dec.yaw_dx,
            pitch_dy=dec.pitch_dy,
            dt_sec=dt_tick,
            visual_motion=motion,
            jumped=dec.jump,
        )

        if dec.stuck_prob >= 0.72:
            self.memory.stuck_streak = max(self.memory.stuck_streak + 1, 2)

        center_diff = self._last_center_diff if self._last_center_diff is not None else motion
        prev_pending = self.critic.pending_click_verify
        prev_kind = self.critic.pending_click_kind
        self.critic.evaluate_tick(motion=motion, center_diff=center_diff, held_keys=held, next_dec=dec)
        if prev_pending:
            hit = center_diff >= 0.028
            self.phase_tracker.record_outcome(
                ActionOutcome(action=prev_kind or "click", channel="motor", succeeded=hit, delta=center_diff)
            )
            adapted = self.physics.record_click_outcome(prev_kind, hit)
            if adapted:
                self._emit(f"[ControlPhysics] {adapted}")
        self.memory.critic_summary = self.critic.summary()

        self.memory.ticks += 1
        n = self.memory.ticks
        self.memory.avg_latency_ms = ((self.memory.avg_latency_ms * (n - 1)) + dec.latency_ms) / n

        if dec.subgoal_done_prob >= 0.88:
            if self.manager_api_key:
                # 2-Tier Manager mode: NEVER terminate the whole game on a sub-goal tick — record & wake Manager!
                self.memory.milestones.append(f"tick {n}: subgoal '{self.memory.current_subgoal[:36]}'")
                self._maybe_launch_manager(jpeg_bytes, force=True)
            else:
                self.memory.milestones.append(f"tick {n}: completed '{self.memory.goal[:36]}'")
                self.motor.emergency_stop()
                self._emit(f"Goal completed in {n} ticks ({self.memory.avg_latency_ms:.0f}ms avg)!")
                self._stop_event.set()
                return

        # Periodically run background Strategic Manager (zero pause on the 60Hz Worker!)
        self._maybe_launch_manager(jpeg_bytes, force=False)

        # Tactical build/mine assist: if Manager commanded 'build' and Worker stalled on idle, nudge aim down & place
        if self.memory.tactical_mode == "build" and dec.primary_action == "idle" and abs(dec.yaw_dx) < 100 and self.critic.build_hits == 0:
            dec = Game3DDecision(
                move="stop",
                yaw_dx=dec.yaw_dx,
                pitch_dy=(dec.pitch_dy if dec.pitch_dy > 15 else 45),
                jump=False,
                primary_action="place_right_click",
                hotbar=dec.hotbar,
                stuck_prob=dec.stuck_prob,
                subgoal_done_prob=dec.subgoal_done_prob,
                confidence=dec.confidence,
                latency_ms=dec.latency_ms,
                input_tokens=dec.input_tokens,
            )

        # Empirical physics adaptation: if app uses discrete taps, translate mine_hold -> mine_burst
        if self.physics.click_mode == "tap" and dec.primary_action == "mine_hold":
            dec = Game3DDecision(
                move=dec.move,
                yaw_dx=dec.yaw_dx,
                pitch_dy=dec.pitch_dy,
                jump=dec.jump,
                primary_action="mine_burst",
                hotbar=dec.hotbar,
                stuck_prob=dec.stuck_prob,
                subgoal_done_prob=dec.subgoal_done_prob,
                confidence=dec.confidence,
                latency_ms=dec.latency_ms,
                input_tokens=dec.input_tokens,
            )

        cmd = game3d_decision_to_motor(dec)
        self.motor.apply_command(cmd)
        self.memory.recent_actions.append(
            f"{dec.move}|dx={dec.yaw_dx}|dy={dec.pitch_dy}|act={dec.primary_action}|jmp={int(dec.jump)}"
        )

    async def _tick_desktop(self) -> None:
        snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
        candidates: Dict[str, str] = {}
        el_map: Dict[str, Any] = {}
        for de in (snap.dom_elements or [])[:120]:
            key = f"dom_{de.dom_id}"
            candidates[key] = f"[DOM] {de.tag}: {de.name[:60]}"
            el_map[key] = ("dom", de)
        for el in (snap.elements or [])[:120]:
            key = f"uia_{el.id}"
            candidates[key] = f"[UIA] {el.control_type}: {el.name[:60]}"
            el_map[key] = ("uia", el)

        state = self.memory.to_prompt_dict([], snap.frame_diff_ratio)
        state["window"] = snap.window_title
        dec = await asyncio.to_thread(
            self.decision2.decide_desktop_tick,
            snap.som_jpeg_bytes,
            state,
            candidates,
            "medium",
        )
        self.memory.ticks += 1
        n = self.memory.ticks
        self.memory.avg_latency_ms = ((self.memory.avg_latency_ms * (n - 1)) + dec.latency_ms) / n

        if dec.goal_done_prob >= 0.88:
            self.memory.milestones.append(f"tick {n}: completed '{self.memory.goal[:36]}'")
            self._emit(f"Desktop goal complete ({n} ticks, {self.memory.avg_latency_ms:.0f}ms avg).")
            self._stop_event.set()
            return

        if not dec.is_safe or dec.action_kind == "escalate" or dec.confidence < 0.45:
            self._emit(f"Paused for voice guidance (action={dec.action_kind}, conf={dec.confidence:.2f}).")
            self._stop_event.set()
            return

        if dec.action_kind in {"click", "double_click"} and dec.target_key in el_map:
            kind, obj = el_map[dec.target_key]
            if kind == "dom" and getattr(self.bridge, "browser_dom", None) is not None:
                await asyncio.to_thread(
                    self.bridge.browser_dom.click_dom_element,
                    obj.dom_id,
                    snap.window_title,
                    dec.action_kind == "double_click",
                )
            elif kind == "uia":
                from schemas import ActionType, Decision, SafetyTier
                d = Decision(
                    action=ActionType.DOUBLE_CLICK if dec.action_kind == "double_click" else ActionType.CLICK,
                    target_element_id=obj.id,
                    target_label=obj.name,
                    safety_tier=SafetyTier.SAFE,
                )
                await asyncio.to_thread(self.bridge.execute, d, snap)
            self.memory.recent_actions.append(f"{dec.action_kind}({dec.target_key})")
            await asyncio.to_thread(self.bridge.wait_for_change, 0.35, 0.045, 0.06)
        elif dec.action_kind in {"scroll_down", "scroll_up"}:
            from schemas import ActionType, Decision, SafetyTier
            d = Decision(
                action=ActionType.SCROLL,
                scroll_delta=(-500 if dec.action_kind == "scroll_down" else 500),
                safety_tier=SafetyTier.SAFE,
            )
            await asyncio.to_thread(self.bridge.execute, d, snap)
            self.memory.recent_actions.append(dec.action_kind)
            await asyncio.sleep(0.15)
        elif dec.action_kind == "press_enter":
            await asyncio.to_thread(self.bridge.execute_key_sequence, ["enter"], 30, snap)
            self.memory.recent_actions.append("enter")
            await asyncio.sleep(0.15)
        else:
            await asyncio.sleep(0.25)

    async def _tick_adaptive(self) -> None:
        """Dynamic AppControlProfile-driven 150ms tick for ANY unfamiliar app, 3D viewport, or game."""
        jpeg_bytes, motion = await asyncio.to_thread(self._fast_grab_frame, 640, 62)
        held = self.motor.current_held_keys()
        prof = None
        if self.interface_mapper is not None and self.memory.ticks % 10 == 0:
            try:
                snap, _ = await asyncio.to_thread(self.bridge.capture_snapshot)
                win_rect = await asyncio.to_thread(self.bridge.get_foreground_window_rect)
                prof = self.interface_mapper.passive_discover(snap, win_rect=win_rect)
            except Exception:
                prof = None

        custom_actions = prof.custom_actions if prof is not None else {
            "orbit_left": "Middle-drag left",
            "orbit_right": "Middle-drag right",
            "zoom_in": "Ctrl+Scroll up",
            "zoom_out": "Ctrl+Scroll down",
            "move_up": "Press Up",
            "move_down": "Press Down",
            "move_left": "Press Left",
            "move_right": "Press Right",
            "idle": "No action",
        }
        hotkeys = prof.discovered_hotkeys if prof is not None else {}
        state = self.memory.to_prompt_dict(held, motion)
        if prof is not None:
            state["app_profile"] = prof.to_compact_summary()

        act, hk_choice, dx, dy, done_p, conf, lat_ms = await asyncio.to_thread(
            self.decision2.decide_dynamic_profile_tick,
            jpeg_bytes,
            state,
            custom_actions,
            hotkeys,
            self._prev_jpeg,
            "low",
        )
        self._prev_jpeg = jpeg_bytes
        self.memory.ticks += 1
        n = self.memory.ticks
        self.memory.avg_latency_ms = ((self.memory.avg_latency_ms * (n - 1)) + lat_ms) / n

        if done_p >= 0.88:
            self.motor.emergency_stop()
            self._emit(f"Adaptive goal done in {n} ticks ({self.memory.avg_latency_ms:.0f}ms avg).")
            self._stop_event.set()
            return

        if act == "zoom_in":
            await asyncio.to_thread(self.bridge.execute_modifier_scroll, 240, ["ctrl"])
        elif act == "zoom_out":
            await asyncio.to_thread(self.bridge.execute_modifier_scroll, -240, ["ctrl"])
        elif act in {"orbit_left", "orbit_right"}:
            step_dx = -110 if act == "orbit_left" else 110
            self.motor.apply_command(MotorCommand(middle_hold=True, look_dx=step_dx, look_dy=dy, look_duration_ms=160))
        elif act == "pan_view":
            self.motor.apply_command(MotorCommand(hold_keys={"shift"}, middle_hold=True, look_dx=dx or 80, look_dy=dy, look_duration_ms=160))
        elif act == "move_up":
            self.motor.apply_command(MotorCommand(tap_keys=["up"]))
        elif act == "move_down":
            self.motor.apply_command(MotorCommand(tap_keys=["down"]))
        elif act == "move_left":
            self.motor.apply_command(MotorCommand(tap_keys=["left"]))
        elif act == "move_right":
            self.motor.apply_command(MotorCommand(tap_keys=["right"]))
        elif act == "action_space":
            self.motor.apply_command(MotorCommand(tap_keys=["space"]))
        elif act == "undo":
            await asyncio.to_thread(self.bridge.execute_key_sequence, ["ctrl+z"], 30)
        else:
            self.motor.apply_command(MotorCommand())
        self.memory.recent_actions.append(f"adaptive:{act}(conf={conf:.2f})")
