"""Phase 2: Arbitrary-Horizon Hierarchical Task Network (HorizonKernel) & MissionBlackboard.

Enables 50-5,000+ step real-world missions (e.g. launching an e-commerce store end-to-end,
multi-app engineering workflows, or multi-stage robotic/game missions) with:
  - Recursive Goal Tree (Goal -> Milestones -> Subtasks -> Granular Steps) persisted to disk
  - Structured MissionBlackboard (facts, URLs, artifacts, blockers) immune to step compaction
  - Automatic Regime Routing (symbolic | discrete_ui | spatial_canvas | continuous_control)
  - Clean Human-in-the-Loop Boundary Pause/Resume (CAPTCHA, 2FA, login, payment, legal sign-off)
  - Automatic Granular Replanning / Decomposition on subtask stall
  - Pluggable Multi-Backend Planner Resilience (custom callable, Gemini, OpenRouter, Ollama)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from cognitive_priors import (
    ALL_REGIMES,
    REGIME_DISCRETE_UI,
    REGIME_SYMBOLIC,
    bootstrap_in_vitro_competence,
    classify_regime,
    format_regime_brief,
)
from episodic_memory import EpisodicMemoryStore
from general_critic import ActionOutcome, PhaseBudgetTracker
from spatiotemporal import TemporalClock

logger = logging.getLogger(__name__)

_HUMAN_BOUNDARY_PATTERNS = (
    ("captcha", re.compile(r"\b(captcha|recaptcha|hcaptcha|turnstile|verify you are human|prove you are human|anti-bot)\b", re.I)),
    ("2fa_otp", re.compile(r"\b(two-factor|2fa|verification code|one-time password|otp|authenticator app|sms code|enter the code sent)\b", re.I)),
    ("payment_checkout", re.compile(r"\b(credit card|card number|cvv|billing info|complete purchase|place order & pay|stripe checkout|paypal login)\b", re.I)),
    ("account_auth", re.compile(r"\b(enter your password|sign in to continue|log in required|oauth consent|authorize application)\b", re.I)),
)


def detect_human_boundary(text: str) -> Optional[str]:
    """Return a clean boundary tag if screen/DOM text shows a CAPTCHA, 2FA, login, or payment gate."""
    s = (text or "").strip()
    if not s:
        return None
    for tag, rx in _HUMAN_BOUNDARY_PATTERNS:
        if rx.search(s):
            return tag
    return None


class MissionBlackboard(BaseModel):
    """Structured working memory persisted across long-horizon subtasks and restarts."""

    facts: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[str] = Field(default_factory=list)
    completed_milestones: List[str] = Field(default_factory=list)
    open_blockers: List[str] = Field(default_factory=list)
    discovered_quirks: List[str] = Field(default_factory=list)
    human_handoff_reason: str = ""

    def put_fact(self, key: str, value: Any) -> None:
        if key:
            self.facts[key] = value

    def add_artifact(self, path_or_url: str) -> None:
        val = (path_or_url or "").strip()
        if val and val not in self.artifacts:
            self.artifacts.append(val)

    def add_milestone(self, label: str) -> None:
        val = (label or "").strip()
        if val and val not in self.completed_milestones:
            self.completed_milestones.append(val)

    def add_quirk(self, note: str) -> None:
        val = (note or "").strip()
        if val and val not in self.discovered_quirks:
            self.discovered_quirks.append(val)

    def to_compact_prompt(self) -> str:
        payload = {
            "facts": self.facts,
            "artifacts": self.artifacts[-8:],
            "completed_milestones": self.completed_milestones[-8:],
            "open_blockers": self.open_blockers[-4:],
            "discovered_quirks": self.discovered_quirks[-5:],
        }
        return json.dumps(payload, ensure_ascii=False)


class MissionNode(BaseModel):
    """Single node in the recursive Hierarchical Task Network."""

    node_id: str
    title: str
    regime: str = REGIME_DISCRETE_UI
    precondition: str = ""
    verification: str = ""
    max_attempts: int = 3
    attempts: int = 0
    status: str = "pending"  # pending | in_progress | blocked_human | done | failed | decomposed
    result_note: str = ""
    children: List["MissionNode"] = Field(default_factory=list)


MissionNode.model_rebuild()


class PlannedNodeSpec(BaseModel):
    """Structured planner output schema for decomposing a goal or stalled node."""

    title: str
    regime: str = REGIME_DISCRETE_UI
    precondition: str = ""
    verification: str = ""


class PlanDecompositionOutput(BaseModel):
    nodes: List[PlannedNodeSpec] = Field(default_factory=list)


class MissionState(BaseModel):
    """Full checkpointed mission state persisted to JSON on disk."""

    mission_id: str
    goal: str
    app_key: str = "global"
    status: str = "active"  # active | paused_human | completed | failed
    root_nodes: List[MissionNode] = Field(default_factory=list)
    blackboard: MissionBlackboard = Field(default_factory=MissionBlackboard)
    total_node_runs: int = 0
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


@dataclass
class NodeExecutionResult:
    """Standardized return packet from any Regime Executor running a MissionNode."""

    status: str  # done | retry | blocked_human | needs_decompose | failed
    note: str = ""
    delta: float = 0.0
    blackboard_updates: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    quirks: List[str] = field(default_factory=list)
    human_reason: str = ""
    child_nodes: List[MissionNode] = field(default_factory=list)


class ResilientPlannerBackend:
    """Multi-provider structured planner with Gemini -> OpenRouter -> Ollama -> Deterministic fallback."""

    def __init__(
        self,
        api_key: str = "",
        gemini_models: tuple[str, ...] = (
            "gemini-3.5-flash-lite",
            "gemini-3.7-flash",
            "gemini-4-helium",
            "gemini-3.1-flash-lite",
        ),
        openrouter_api_key: str = "",
        openrouter_model: str = "qwen/qwen2.5-72b-instruct:free",
        ollama_base_url: str = "",
        ollama_model: str = "",
        custom_decomposer: Optional[Callable[[str, str, MissionBlackboard], List[PlannedNodeSpec]]] = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.gemini_models = gemini_models
        self.openrouter_api_key = (openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        self.openrouter_model = (openrouter_model or os.getenv("OPENROUTER_TEXT_MODEL", "qwen/qwen2.5-72b-instruct:free")).strip()
        self.ollama_base_url = (ollama_base_url or os.getenv("OLLAMA_BASE_URL", "")).strip().rstrip("/")
        self.ollama_model = (ollama_model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")).strip()
        self.custom_decomposer = custom_decomposer
        self._daily_exhausted: set[str] = set()
        self._cooldown_until: Dict[str, float] = {}

    def _call_gemini(self, prompt: str) -> Optional[PlanDecompositionOutput]:
        if not self.api_key:
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta", "timeout": 18000})
            now = time.monotonic()
            candidates = [
                m for m in self.gemini_models
                if m and m not in self._daily_exhausted and self._cooldown_until.get(m, 0.0) <= now
            ]
            if not candidates:
                rem = [m for m in self.gemini_models if m and m not in self._daily_exhausted]
                if rem:
                    rem.sort(key=lambda m: self._cooldown_until.get(m, 0.0))
                    candidates = [rem[0]]
            for model_name in candidates:
                try:
                    kw: Dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": PlanDecompositionOutput,
                        "temperature": 0.1,
                    }
                    if "lite" not in model_name.lower():
                        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[prompt],
                        config=types.GenerateContentConfig(**kw),
                    )
                    if resp.text:
                        return PlanDecompositionOutput.model_validate_json(resp.text)
                except Exception as exc:
                    err_s = str(exc).lower()
                    if any(k in err_s for k in ("404", "not_found", "per day", "perday", "generaterequestsperday")):
                        self._daily_exhausted.add(model_name)
                    elif any(k in err_s for k in ("429", "resource_exhausted", "503", "504", "timeout", "deadline")):
                        self._cooldown_until[model_name] = time.monotonic() + 18.0
                    logger.debug("Planner Gemini %s failed: %s", model_name, exc)
        except Exception as exc:
            logger.debug("Planner Gemini unavailable: %s", exc)
        return None

    def _call_openai_compat(self, base_url: str, api_key: str, model: str, prompt: str) -> Optional[PlanDecompositionOutput]:
        if not base_url or not model:
            return None
        try:
            import httpx

            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = {
                "model": model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": 'Return strict JSON matching {"nodes":[{"title":"...","regime":"symbolic|discrete_ui|spatial_canvas|continuous_control","precondition":"...","verification":"..."}]}.',
                    },
                    {"role": "user", "content": prompt},
                ],
            }
            with httpx.Client(timeout=18.0) as client:
                r = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
                r.raise_for_status()
                content = r.json()["choices"][0]["message"]["content"]
                return PlanDecompositionOutput.model_validate_json(content)
        except Exception as exc:
            logger.debug("Planner OpenAI-compat (%s) failed: %s", base_url, exc)
        return None

    def decompose(
        self,
        goal: str,
        context_note: str,
        blackboard: MissionBlackboard,
        allow_remote: bool = True,
    ) -> List[PlannedNodeSpec]:
        """Decompose any high-level goal or stalled subtask into regime-tagged milestones."""
        if self.custom_decomposer is not None:
            specs = self.custom_decomposer(goal, context_note, blackboard)
            if specs:
                return specs

        if allow_remote:
            now_clock = TemporalClock().to_compact_dict(include_wall_clock=True)
            prompt = (
                "Decompose this goal into 3-6 crisp, sequential, verifiable milestones.\n"
                f"CURRENT_TIME: {now_clock.get('local_time')} ({now_clock.get('weekday')})\n"
                f"GOAL: {goal}\n"
                f"CONTEXT: {context_note}\n"
                f"BLACKBOARD: {blackboard.to_compact_prompt()}\n"
                "For each milestone, assign `regime` to one of: "
                "'symbolic' (prepare files/CSV/images/code/API offline), "
                "'discrete_ui' (browser/desktop forms, admin panels, settings), "
                "'spatial_canvas' (maps, drawing, CAD, visual design), or "
                "'continuous_control' (real-time 3D, drone, sim, robotics).\n"
                "Always include concrete `verification` criteria and end with an audit/verification step."
            )
            out = self._call_gemini(prompt)
            if out is None and self.openrouter_api_key:
                out = self._call_openai_compat("https://openrouter.ai/api/v1", self.openrouter_api_key, self.openrouter_model, prompt)
            if out is None and self.ollama_base_url:
                out = self._call_openai_compat(f"{self.ollama_base_url}/v1", "", self.ollama_model, prompt)
            if out is not None and out.nodes:
                cleaned: List[PlannedNodeSpec] = []
                for n in out.nodes[:8]:
                    reg = n.regime if n.regime in ALL_REGIMES else classify_regime(n.title)
                    cleaned.append(PlannedNodeSpec(title=n.title, regime=reg, precondition=n.precondition, verification=n.verification))
                return cleaned

        return self._deterministic_decompose(goal, context_note)

    @staticmethod
    def _deterministic_decompose(goal: str, context_note: str = "") -> List[PlannedNodeSpec]:
        """Zero-network structural fallback decomposer respecting universal workflow phases."""
        primary_regime = classify_regime(goal)
        g_low = (goal or "").lower()

        # Multi-phase web/business build pattern (e.g. e-commerce store, site setup)
        if any(k in g_low for k in ("store", "ecommerce", "e-commerce", "shopify", "woocommerce", "website", "catalog")):
            return [
                PlannedNodeSpec(
                    title="Inspect target platform and confirm account/dashboard surface",
                    regime=REGIME_DISCRETE_UI,
                    precondition="Target platform URL or browser available",
                    verification="Admin/dashboard or onboarding page is visibly loaded",
                ),
                PlannedNodeSpec(
                    title="Prepare structured catalog, copy, and visual assets offline",
                    regime=REGIME_SYMBOLIC,
                    precondition="Store niche/requirements defined on blackboard",
                    verification="Catalog JSON/CSV and assets exist and validate on disk",
                ),
                PlannedNodeSpec(
                    title="Configure store settings, upload catalog, and apply layout",
                    regime=REGIME_DISCRETE_UI,
                    precondition="Authenticated admin session and validated offline assets",
                    verification="Products, pricing, and theme appear saved in admin panel",
                ),
                PlannedNodeSpec(
                    title="End-to-end storefront preview and checkout verification",
                    regime=REGIME_DISCRETE_UI,
                    precondition="Store configuration saved",
                    verification="Live preview displays products, images, prices, and working cart",
                ),
            ]

        if primary_regime == "continuous_control":
            return [
                PlannedNodeSpec(
                    title="Inspect HUD/controls and run bounded Active System-ID probe",
                    regime="continuous_control",
                    precondition="Target sim/controller surface active in foreground",
                    verification="ControlPhysics Jacobian (polarity, gain, tap/hold) calibrated",
                ),
                PlannedNodeSpec(
                    title=f"Execute closed-loop damped control for: {goal[:72]}",
                    regime="continuous_control",
                    precondition="ControlPhysics calibrated and neutral failsafe armed",
                    verification="Target waypoints/objectives achieved within tolerance",
                ),
            ]

        return [
            PlannedNodeSpec(
                title=f"Inspect active environment & preconditions for: {goal[:64]}",
                regime=primary_regime,
                verification="Target surface confirmed loaded and ready",
            ),
            PlannedNodeSpec(
                title=f"Execute core deliverable: {goal[:72]}",
                regime=primary_regime,
                verification="Core output visibly created or applied",
            ),
            PlannedNodeSpec(
                title="Verify final output state against all goal requirements",
                regime=primary_regime,
                verification="All deliverables verified on screen or disk",
            ),
        ]


class HorizonKernel:
    """Persistent arbitrary-horizon mission orchestrator with blackboard, handoff & replanning."""

    def __init__(
        self,
        missions_dir: str = "memory/missions",
        memory_store: Optional[EpisodicMemoryStore] = None,
        planner: Optional[ResilientPlannerBackend] = None,
        allow_remote_planner: bool = True,
    ) -> None:
        self.missions_dir = Path(missions_dir)
        self.missions_dir.mkdir(parents=True, exist_ok=True)
        self.memory_store = memory_store or EpisodicMemoryStore()
        bootstrap_in_vitro_competence(memory_store=self.memory_store)
        self.planner = planner or ResilientPlannerBackend()
        self.allow_remote_planner = allow_remote_planner

    def _mission_path(self, mission_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", mission_id)[:64]
        return self.missions_dir / f"{safe}.json"

    def save_mission(self, mission: MissionState) -> Path:
        mission.updated_at = time.time()
        p = self._mission_path(mission.mission_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(mission.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(p)
        return p

    def load_mission(self, mission_id: str) -> Optional[MissionState]:
        p = self._mission_path(mission_id)
        if not p.exists():
            return None
        return MissionState.model_validate_json(p.read_text(encoding="utf-8"))

    def create_mission(
        self,
        goal: str,
        app_key: str = "global",
        initial_facts: Optional[Dict[str, Any]] = None,
        nodes: Optional[List[MissionNode]] = None,
        mission_id: str = "",
    ) -> MissionState:
        mid = mission_id.strip() or f"mission_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        bb = MissionBlackboard(facts=dict(initial_facts or {}))
        if nodes is None:
            specs = self.planner.decompose(goal, "Initial mission decomposition", bb, allow_remote=self.allow_remote_planner)
            root_nodes = [
                MissionNode(
                    node_id=f"M{i}",
                    title=sp.title,
                    regime=sp.regime if sp.regime in ALL_REGIMES else classify_regime(sp.title),
                    precondition=sp.precondition,
                    verification=sp.verification,
                )
                for i, sp in enumerate(specs, start=1)
            ]
        else:
            root_nodes = list(nodes)

        state = MissionState(
            mission_id=mid,
            goal=goal.strip(),
            app_key=(app_key or "global").strip().lower(),
            root_nodes=root_nodes,
            blackboard=bb,
        )
        self.save_mission(state)
        return state

    @staticmethod
    def _iter_leaves(nodes: List[MissionNode]):
        for node in nodes:
            if node.children:
                yield from HorizonKernel._iter_leaves(node.children)
            else:
                yield node

    @staticmethod
    def next_actionable_node(mission: MissionState) -> Optional[MissionNode]:
        for leaf in HorizonKernel._iter_leaves(mission.root_nodes):
            if leaf.status in {"pending", "in_progress"}:
                return leaf
        return None

    @staticmethod
    def all_leaves_done(mission: MissionState) -> bool:
        leaves = list(HorizonKernel._iter_leaves(mission.root_nodes))
        return bool(leaves) and all(n.status == "done" for n in leaves)

    def resume_mission(
        self,
        mission_id: str,
        human_note: str = "",
        blackboard_updates: Optional[Dict[str, Any]] = None,
    ) -> Optional[MissionState]:
        """Clear a human-boundary pause (login/CAPTCHA/payment) and mark blocked nodes runnable."""
        mission = self.load_mission(mission_id)
        if mission is None:
            return None
        mission.status = "active"
        mission.blackboard.human_handoff_reason = ""
        mission.blackboard.open_blockers.clear()
        if human_note:
            mission.blackboard.put_fact("last_human_handoff", human_note)
        for k, v in (blackboard_updates or {}).items():
            mission.blackboard.put_fact(k, v)
        for leaf in self._iter_leaves(mission.root_nodes):
            if leaf.status == "blocked_human":
                leaf.status = "pending"
        self.save_mission(mission)
        return mission

    def run_mission(
        self,
        mission: MissionState,
        executors: Dict[str, Callable[[MissionNode, MissionBlackboard, str], NodeExecutionResult]],
        max_node_runs: int = 100,
    ) -> MissionState:
        """Execute a mission across arbitrary regimes & depth with checkpointing, replanning & handoff."""
        budget = PhaseBudgetTracker(current_phase="mission", max_stale_cycles=3)

        for _ in range(max(1, int(max_node_runs))):
            if mission.status in {"paused_human", "completed", "failed"}:
                break
            node = self.next_actionable_node(mission)
            if node is None:
                mission.status = "completed" if self.all_leaves_done(mission) else "failed"
                break

            node.status = "in_progress"
            node.attempts += 1
            mission.total_node_runs += 1
            brief = format_regime_brief(
                regime=node.regime,
                goal=f"{mission.goal} | {node.title}",
                app_key=mission.app_key,
                memory_store=self.memory_store,
            )

            executor = executors.get(node.regime) or executors.get("default")
            if executor is None:
                node.status = "failed"
                node.result_note = f"No executor registered for regime '{node.regime}'"
                mission.status = "failed"
                self.save_mission(mission)
                break

            res = executor(node, mission.blackboard, brief)

            # Apply blackboard mutations immediately before any status decision
            for k, v in res.blackboard_updates.items():
                mission.blackboard.put_fact(k, v)
            for art in res.artifacts:
                mission.blackboard.add_artifact(art)
            for q in res.quirks:
                mission.blackboard.add_quirk(q)

            # Check explicit or text-detected human boundary
            auto_boundary = detect_human_boundary(res.note) if res.status != "done" else None
            if res.status == "blocked_human" or auto_boundary:
                reason = res.human_reason or auto_boundary or res.note or "Human action required"
                node.status = "blocked_human"
                node.result_note = reason
                mission.status = "paused_human"
                mission.blackboard.human_handoff_reason = reason
                if reason not in mission.blackboard.open_blockers:
                    mission.blackboard.open_blockers.append(reason)
                self.save_mission(mission)
                return mission

            if res.status == "done":
                node.status = "done"
                node.result_note = res.note or "Verified complete"
                mission.blackboard.add_milestone(f"{node.node_id}: {node.title[:64]}")
                budget.record_outcome(ActionOutcome(action=node.title[:32], channel=node.regime, succeeded=True, delta=max(0.1, res.delta)))
            elif res.status == "needs_decompose" or (res.status == "retry" and node.attempts >= 2 and not node.children):
                # Adaptive granular decomposition on stall!
                if res.child_nodes:
                    children = res.child_nodes
                else:
                    specs = self.planner.decompose(
                        node.title,
                        f"Subtask stalled after {node.attempts} attempt(s): {res.note}",
                        mission.blackboard,
                        allow_remote=self.allow_remote_planner,
                    )
                    children = [
                        MissionNode(
                            node_id=f"{node.node_id}.{idx}",
                            title=sp.title,
                            regime=sp.regime if sp.regime in ALL_REGIMES else node.regime,
                            precondition=sp.precondition,
                            verification=sp.verification,
                        )
                        for idx, sp in enumerate(specs[:4], start=1)
                    ]
                if children:
                    node.children = children
                    node.status = "decomposed"
                    node.result_note = f"Decomposed into {len(children)} finer subtasks: {res.note[:80]}"
                else:
                    node.status = "failed"
                    node.result_note = res.note or "Decomposition yielded no subtasks"
                budget.record_outcome(ActionOutcome(action=node.title[:32], channel=node.regime, succeeded=False, delta=res.delta, reason=res.note))
            elif res.status == "retry":
                if node.attempts >= node.max_attempts:
                    node.status = "failed"
                    node.result_note = f"Exhausted {node.max_attempts} attempts: {res.note}"
                    mission.status = "failed"
                else:
                    node.status = "pending"
                    node.result_note = res.note
                budget.record_outcome(ActionOutcome(action=node.title[:32], channel=node.regime, succeeded=False, delta=res.delta, reason=res.note))
            else:
                node.status = "failed"
                node.result_note = res.note or "Executor failed"
                mission.status = "failed"
                budget.record_outcome(ActionOutcome(action=node.title[:32], channel=node.regime, succeeded=False, delta=res.delta, reason=res.note))

            self.save_mission(mission)

        if mission.status == "active" and self.all_leaves_done(mission):
            mission.status = "completed"
            self.save_mission(mission)

        # Persist distilled mission episode into long-term SQLite memory
        if mission.status == "completed":
            lesson = (
                f"Completed {len(mission.blackboard.completed_milestones)} milestones across "
                f"{mission.total_node_runs} runs. Artifacts: {mission.blackboard.artifacts[-3:]}"
            )
            self.memory_store.record_episode(
                app_key=mission.app_key,
                goal=mission.goal,
                outcome="DONE",
                lesson=lesson,
            )

        return mission
