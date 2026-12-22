"""System 2 Advisor (gemini-flash-latest + gemini-3.1-flash-lite fallback): precision grounding, continual learning & workflow generalization."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from workflow_recorder import GeneralizedWorkflow, RecordedSession

logger = logging.getLogger(__name__)




def map_crop_norm_to_screen_norm(
    crop_x_norm: int,
    crop_y_norm: int,
    crop_box: Tuple[int, int, int, int],
    screen_w: int,
    screen_h: int,
) -> Tuple[int, int]:
    """Project local 0..1000 coordinates inside a cropped native-res region back to full-screen 0..1000."""
    x1, y1, x2, y2 = crop_box
    px = x1 + (max(0, min(1000, crop_x_norm)) / 1000.0) * max(1, (x2 - x1) - 1)
    py = y1 + (max(0, min(1000, crop_y_norm)) / 1000.0) * max(1, (y2 - y1) - 1)
    sx = int(round(px / max(1, screen_w - 1) * 1000.0))
    sy = int(round(py / max(1, screen_h - 1) * 1000.0))
    return max(0, min(1000, sx)), max(0, min(1000, sy))


class PrecisionTargetResult(BaseModel):
    found: bool = False
    x_norm: int = Field(default=500, ge=0, le=1000)
    y_norm: int = Field(default=500, ge=0, le=1000)
    reason: str = ""


class ScreenInspectionResult(BaseModel):
    verified: bool = False
    observation: str = Field(..., description="Exact factual description of what is visible on screen")
    recommended_next_step: str = Field(default="", description="Concrete next action if something needs fixing")
    target_x_norm: Optional[int] = Field(default=None, ge=0, le=1000)
    target_y_norm: Optional[int] = Field(default=None, ge=0, le=1000)


class LessonItem(BaseModel):
    app_key: str = Field(
        ...,
        description="Short lowercase app or site key, e.g. 'youtube', 'google chrome', 'paint', 'global'",
    )
    rule: str = Field(
        ...,
        description="Concise actionable 1-sentence lesson to avoid repeating the mistake",
    )


class ReflectionResult(BaseModel):
    lessons: List[LessonItem] = Field(default_factory=list)


def _norm_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)[:40] or "global"


class PlaybookMemory:
    """Persistent, capped, self-updating local playbook stored in memory/playbook.json."""

    def __init__(self, path: str = "memory/playbook.json", max_rules_per_app: int = 6) -> None:
        self.path = Path(path)
        self.max_rules_per_app = max_rules_per_app
        self._data: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._data = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw
        except Exception as exc:
            logger.warning("Failed to load playbook %s (%s); starting fresh.", self.path, exc)
            self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def upsert_lessons(self, lessons: List[LessonItem], source_goal: str = "") -> int:
        added = 0
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        for item in lessons:
            key = _norm_key(item.app_key)
            rule = item.rule.strip()
            if len(rule) < 8:
                continue
            bucket = self._data.setdefault(key, [])
            rule_tokens = set(re.findall(r"[a-z0-9]+", rule.lower()))
            replaced = False
            for existing in bucket:
                ex_tokens = set(re.findall(r"[a-z0-9]+", existing.get("rule", "").lower()))
                if rule_tokens and ex_tokens:
                    jaccard = len(rule_tokens & ex_tokens) / max(1, len(rule_tokens | ex_tokens))
                    if jaccard >= 0.65:
                        existing["rule"] = rule
                        existing["updated_at"] = now
                        existing["hits"] = int(existing.get("hits", 1)) + 1
                        replaced = True
                        break
            if not replaced:
                bucket.append(
                    {
                        "rule": rule,
                        "updated_at": now,
                        "source_goal": source_goal[:80],
                        "hits": 1,
                    }
                )
                added += 1
            if len(bucket) > self.max_rules_per_app:
                bucket.sort(key=lambda r: (r.get("hits", 1), r.get("updated_at", "")), reverse=True)
                self._data[key] = bucket[: self.max_rules_per_app]

        if lessons:
            self._save()
        return added

    def retrieve_for_context(self, window_title: str, goal: str, limit: int = 5) -> List[str]:
        if not self._data:
            return []
        haystack = f"{window_title} {goal}".lower()
        matched: List[str] = []
        for key, rules in self._data.items():
            if key == "global":
                continue
            if key in haystack or any(tok in haystack for tok in key.split() if len(tok) >= 4):
                for entry in rules:
                    matched.append(f"[{key}] {entry['rule']}")
        for entry in self._data.get("global", []):
            matched.append(f"[global] {entry['rule']}")
        return matched[:limit]

    def format_prompt_block(self, window_title: str, goal: str, limit: int = 5) -> str:
        rules = self.retrieve_for_context(window_title, goal, limit=limit)
        if not rules:
            return ""
        return "Learned Playbook Rules (apply these to avoid past mistakes):\n- " + "\n- ".join(rules)


class System2Advisor:
    """Async System 2 helper using gemini-flash-latest with automatic gemini-3.1-flash-lite fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-flash-latest",
        fallback_model: str = "gemini-3.1-flash-lite",
        playbook_path: str = "memory/playbook.json",
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model
        self._exhausted_models: set[str] = set()
        self._cooldown_until: Dict[str, float] = {}
        self._rate_cooldown_sec: float = 25.0
        self.memory = PlaybookMemory(path=playbook_path)
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

    def _mark_rate_limited(self, model_name: str) -> None:
        self._exhausted_models.add(model_name)
        if not hasattr(self, "_cooldown_until") or self._cooldown_until is None:
            self._cooldown_until = {}
        cd = float(getattr(self, "_rate_cooldown_sec", 25.0))
        self._cooldown_until[model_name] = time.monotonic() + cd

    def _model_chain(self) -> List[str]:
        now = time.monotonic()
        cooldowns = getattr(self, "_cooldown_until", None) or {}
        chain = []
        for m in (self.model, self.fallback_model):
            if not m or m in chain:
                continue
            if m in self._exhausted_models:
                exp = cooldowns.get(m)
                if exp is not None and now >= exp:
                    # Cooldown expired: automatically recover the model
                    self._exhausted_models.discard(m)
                    cooldowns.pop(m, None)
                else:
                    continue
            chain.append(m)
        return chain

    async def locate_exact_target(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        goal: str,
        window_title: str,
        prev_xy: Tuple[Optional[int], Optional[int]],
    ) -> Optional[Tuple[int, int, str]]:
        """On-demand precision vision check with automatic fallback to gemini-3.1-flash-lite."""
        prompt = (
            "You are a precision Windows UI grounding verifier.\n"
            f"Active window: {window_title}\n"
            f"User goal: {goal}\n"
            f"Target to click: {target_label}\n"
            f"Previous missed click (norm 0..1000): {prev_xy}\n\n"
            "Look carefully at the screenshot (clean image or 0..1000 labeled rulers). "
            "Find the EXACT center of the requested target in normalized 0..1000 integer coordinates (x_norm, y_norm). "
            "If the target is not visible on screen, set found=false."
        )

        for idx, model_name in enumerate(self._model_chain()):
            timeout_sec = 2.8 if idx == 0 else 3.2

            def _call(m: str = model_name) -> Optional[PrecisionTargetResult]:
                resp = self._client.models.generate_content(
                    model=m,
                    contents=[
                        self._types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=self._types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PrecisionTargetResult,
                        temperature=0.1,
                    ),
                )
                if not resp.text:
                    return None
                return PrecisionTargetResult.model_validate_json(resp.text)

            try:
                res = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_sec)
                if res and res.found:
                    logger.info(
                        "System2 (%s) precision target '%s' -> (%d, %d): %s",
                        model_name,
                        target_label,
                        res.x_norm,
                        res.y_norm,
                        res.reason,
                    )
                    return res.x_norm, res.y_norm, res.reason
                return None
            except asyncio.TimeoutError:
                logger.warning("System2 (%s) timed out (>%.1fs); trying fallback...", model_name, timeout_sec)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self._mark_rate_limited(model_name)
                    logger.warning("System2 (%s) quota exhausted (429); switching to fallback for this session.", model_name)
                else:
                    logger.warning("System2 (%s) failed (%s); trying fallback...", model_name, exc)

        return None

    async def reflect_and_learn(
        self,
        goal: str,
        window_title: str,
        attempts: List[str],
        outcome: str,
        user_feedback: str = "",
    ) -> List[LessonItem]:
        """Distill a completed or failed run into 1-2 reusable per-app rules with fallback."""
        if not attempts and not user_feedback:
            return []

        existing = self.memory.retrieve_for_context(window_title, goal, limit=6)
        prompt = (
            "You are a continual-learning reflection module for a Windows PC automation agent.\n"
            "Analyze the short run below and extract 1 to 2 crisp, reusable, concrete lessons so the agent "
            "avoids repeating mistakes on this PC. Ignore trivial or one-off noise; return an empty list if nothing useful was learned.\n\n"
            f"Goal: {goal}\n"
            f"Active window: {window_title}\n"
            f"Outcome: {outcome}\n"
            f"User feedback: {user_feedback or 'None'}\n"
            f"Action history:\n" + "\n".join(attempts[-10:]) + "\n\n"
            f"Existing playbook rules:\n" + ("\n".join(existing) if existing else "None") + "\n\n"
            "Return concise 1-sentence rules keyed by short lowercase app_key (e.g. 'youtube', 'google chrome', 'paint', 'global')."
        )

        for model_name in self._model_chain():
            def _call(m: str = model_name) -> Optional[ReflectionResult]:
                resp = self._client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=self._types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ReflectionResult,
                        temperature=0.2,
                    ),
                )
                if not resp.text:
                    return None
                return ReflectionResult.model_validate_json(resp.text)

            try:
                res = await asyncio.wait_for(asyncio.to_thread(_call), timeout=8.0)
                if res and res.lessons:
                    added = self.memory.upsert_lessons(res.lessons, source_goal=goal)
                    logger.info(
                        "System2 (%s) learned %d rule(s) (%d new) saved to %s.",
                        model_name,
                        len(res.lessons),
                        added,
                        self.memory.path,
                    )
                    return res.lessons
                return []
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self._mark_rate_limited(model_name)
                    logger.warning("System2 reflection (%s) quota exhausted (429); using fallback.", model_name)
                else:
                    logger.warning("System2 reflection (%s) failed (%s); trying fallback...", model_name, exc)

        return []

    async def generalize_workflow(
        self,
        session: "RecordedSession",
    ) -> Optional["GeneralizedWorkflow"]:
        """Convert a recorded user demonstration (events + screen keyframes) into a reusable, parameterized workflow."""
        from workflow_recorder import GeneralizedWorkflow

        if session.meaningful_event_count == 0:
            return None

        t0 = session.started_at
        trace_lines = [ev.to_prompt_line(t0) for ev in session.events[:80]]
        narration = session.user_narration or "None"

        prompt = (
            "You are a Programming-by-Demonstration (PbD) workflow generalizer for a Windows PC automation agent.\n"
            "The user just recorded themselves performing a task on Windows. Below is the chronological log of their "
            "actions (with active window titles, exact Windows UIA control names under their cursor, typed text, hotkeys, "
            "and normalized 0..1000 coordinates) plus attached keyframe screenshots (orange rings show where the user clicked).\n\n"
            "YOUR JOB:\n"
            "1. Infer the user's true high-level goal and ignore accidental misclicks, hesitations, or redundant clicks.\n"
            "2. Generalize variable inputs (search queries, filenames, URLs, recipient names, typed messages) into clean "
            "`parameters` with `{{param_name}}` placeholders in `value_template`, keeping the user's demonstrated text as `example_value`.\n"
            "3. Produce a clean, sequential list of intent-level `steps` that our live agent can reliably replay EVEN IF windows "
            "have moved or resized. Prefer semantic UIA control labels (`target_control_hint`) and deterministic tools "
            "(`launch_app`, `focus_window`, `click_ui`, `type_text`, `press_hotkey`, `drag_mouse`, `scroll_screen`, `close_window`) "
            "over raw coordinates.\n"
            "4. Add a concise `verification_check` for each step so the agent knows it succeeded.\n\n"
            f"Recording duration: {session.duration_sec:.1f}s\n"
            f"User voice narration during recording: {narration}\n"
            "Recorded Action Trace:\n" + "\n".join(trace_lines)
        )

        # Attach up to 8 evenly spaced keyframes to keep latency fast & token usage modest
        kfs = session.keyframes
        if len(kfs) > 8:
            step_sz = (len(kfs) - 1) / 7.0
            chosen_kfs = [kfs[int(round(i * step_sz))] for i in range(8)]
        else:
            chosen_kfs = kfs

        contents: List[Any] = []
        for idx, jpeg_bytes in chosen_kfs:
            contents.append(f"Keyframe #{idx}:")
            contents.append(self._types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
        contents.append(prompt)

        for model_name in self._model_chain():
            def _call(m: str = model_name) -> Optional[GeneralizedWorkflow]:
                resp = self._client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=self._types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=GeneralizedWorkflow,
                        temperature=0.2,
                    ),
                )
                if not resp.text:
                    return None
                return GeneralizedWorkflow.model_validate_json(resp.text)

            try:
                wf = await asyncio.wait_for(asyncio.to_thread(_call), timeout=18.0)
                if wf and wf.steps:
                    wf.raw_events_count = session.meaningful_event_count
                    wf.created_at = time.strftime("%Y-%m-%d %H:%M:%S")
                    logger.info(
                        "System2 (%s) generalized workflow '%s' (%d steps, %d params).",
                        model_name,
                        wf.name,
                        len(wf.steps),
                        len(wf.parameters),
                    )
                    return wf
                return None
            except asyncio.TimeoutError:
                logger.warning("System2 workflow generalization (%s) timed out; trying fallback...", model_name)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self._mark_rate_limited(model_name)
                    logger.warning("System2 workflow generalization (%s) quota exhausted (429); using fallback.", model_name)
                else:
                    logger.warning("System2 workflow generalization (%s) failed (%s); trying fallback...", model_name, exc)

        return None

    async def inspect_and_verify_screen(
        self,
        jpeg_bytes: bytes,
        question: str,
        goal: str,
        window_title: str,
    ) -> Optional[Dict[str, Any]]:
        """Multimodal System 2 visual inspection & pre-submit verification on the live screenshot."""
        prompt = (
            "You are a sharp, brutally honest multimodal visual verifier for a Windows PC automation agent.\n"
            f"Active window: {window_title}\n"
            f"Current goal: {goal}\n"
            f"Question / Verification check: {question}\n\n"
            "Look closely at the screenshot (with cyan 0..1000 rulers and green cursor ring). "
            "Report ONLY what is truly visible — never guess or flatter. "
            "If checking a map pin, form input, or game board, state whether it is actually correct (`verified`), "
            "and if a specific visual target needs to be clicked, return its exact 0..1000 coordinates (`target_x_norm`, `target_y_norm`)."
        )
        for idx, model_name in enumerate(self._model_chain()):
            timeout_sec = 3.5 if idx == 0 else 4.5

            def _call(m: str = model_name) -> Optional[ScreenInspectionResult]:
                resp = self._client.models.generate_content(
                    model=m,
                    contents=[
                        self._types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=self._types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ScreenInspectionResult,
                        temperature=0.1,
                    ),
                )
                if not resp.text:
                    return None
                return ScreenInspectionResult.model_validate_json(resp.text)

            try:
                res = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_sec)
                if res is not None:
                    logger.info("System2 (%s) visual verify: verified=%s | %s", model_name, res.verified, res.observation[:90])
                    return res.model_dump()
            except asyncio.TimeoutError:
                logger.warning("System2 visual inspect (%s) timed out; trying fallback...", model_name)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self._mark_rate_limited(model_name)
                else:
                    logger.warning("System2 visual inspect (%s) failed (%s); trying fallback...", model_name, exc)
        return None

    async def refine_target_on_crop(
        self,
        crop_jpeg_bytes: bytes,
        crop_box: Tuple[int, int, int, int],
        screen_w: int,
        screen_h: int,
        target_label: str,
        goal: str,
        window_title: str,
    ) -> Optional[Tuple[int, int, str]]:
        """Stage-2 surgical aiming on a native-resolution zoomed crop (turns ±25px misses into ±3px hits)."""
        prompt = (
            "You are Stage 2 of a coarse-to-fine Windows UI aiming system.\n"
            f"Active window: {window_title}\n"
            f"Goal: {goal}\n"
            f"EXACT target to click: {target_label}\n\n"
            "This image is a NATIVE-RESOLUTION zoomed crop with labeled cyan 0..1000 edge ticks on all four edges (200, 400, 600, 800). "
            "The hollow amber crosshair ring marks the rough Stage-1 guess (the target sits inside or near it). "
            "Find the EXACT center of the requested target in this crop's local 0..1000 coordinates (x_norm, y_norm). "
            "If the target is NOT inside this crop, set found=false."
        )
        for idx, model_name in enumerate(self._model_chain()):
            timeout_sec = 2.6 if idx == 0 else 3.2

            def _call(m: str = model_name) -> Optional[PrecisionTargetResult]:
                resp = self._client.models.generate_content(
                    model=m,
                    contents=[
                        self._types.Part.from_bytes(data=crop_jpeg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=self._types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PrecisionTargetResult,
                        temperature=0.05,
                    ),
                )
                if not resp.text:
                    return None
                return PrecisionTargetResult.model_validate_json(resp.text)

            try:
                res = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_sec)
                if res and res.found:
                    sx, sy = map_crop_norm_to_screen_norm(res.x_norm, res.y_norm, crop_box, screen_w, screen_h)
                    logger.info(
                        "System2 Stage-2 crop (%s) '%s' -> crop(%d,%d) => screen(%d,%d)",
                        model_name, target_label, res.x_norm, res.y_norm, sx, sy,
                    )
                    return sx, sy, res.reason
                return None
            except asyncio.TimeoutError:
                logger.warning("System2 Stage-2 crop (%s) timed out; trying fallback...", model_name)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    self._mark_rate_limited(model_name)
                else:
                    logger.warning("System2 Stage-2 crop (%s) failed (%s).", model_name, exc)
        return None
