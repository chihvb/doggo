"""v18: On-the-Fly Skill & Tool Synthesis (memory/learned_skills/skills.json) with Decision 2 150ms skill selection."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from programmatic_tools import classify_python_script
from schemas import SafetyTier

logger = logging.getLogger(__name__)


@dataclass
class LearnedSkill:
    """Reusable parameterized macro or validated Channel-1 Python tool synthesized on the fly."""

    skill_id: str
    name: str
    description: str
    app_key: str = "global"
    kind: str = "action_batch"  # action_batch | python_worker
    parameters: List[str] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    python_code: str = ""
    success_count: int = 0
    fail_count: int = 0
    created_at: float = 0.0


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "skill").lower()).strip("_")[:48] or "skill"


def _extract_placeholders(obj: Any) -> List[str]:
    found: List[str] = []
    text = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    for m in re.findall(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}", text):
        if m not in found:
            found.append(m)
    return found


def _substitute_placeholders(obj: Any, params: Dict[str, Any]) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in params.items():
            out = re.sub(r"\{\{\s*" + re.escape(str(k)) + r"\s*\}\}", str(v), out)
        return out
    if isinstance(obj, list):
        return [_substitute_placeholders(x, params) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, params) for k, v in obj.items()}
    return obj


class SkillSynthesizer:
    """Stores, synthesizes, instantiates, and matches reusable learned skills on the fly."""

    def __init__(self, path: str = "memory/learned_skills/skills.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._skills: Dict[str, LearnedSkill] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    sk = LearnedSkill(**item)
                    self._skills[sk.skill_id] = sk
        except Exception as exc:
            logger.debug("Failed loading learned skills: %s", exc)

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        payload = [asdict(s) for s in self._skills.values()]
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def list_skills(self, app_key: str = "") -> List[LearnedSkill]:
        if not app_key:
            return list(self._skills.values())
        ak = app_key.lower().strip()
        return [s for s in self._skills.values() if s.app_key in {"global", ak}]

    def get(self, name_or_id: str) -> Optional[LearnedSkill]:
        key = _slug(name_or_id)
        if key in self._skills:
            return self._skills[key]
        low = (name_or_id or "").strip().lower()
        for sk in self._skills.values():
            if sk.name.lower() == low or low in sk.name.lower():
                return sk
        return None

    def register_action_skill(
        self,
        name: str,
        description: str,
        steps: List[Dict[str, Any]],
        app_key: str = "global",
    ) -> Tuple[bool, str, Optional[LearnedSkill]]:
        if not steps:
            return False, "Action skill requires at least 1 step.", None
        sid = _slug(name)
        params = _extract_placeholders(steps)
        sk = LearnedSkill(
            skill_id=sid,
            name=name.strip(),
            description=description.strip() or name.strip(),
            app_key=(app_key or "global").strip().lower(),
            kind="action_batch",
            parameters=params,
            steps=steps[:16],
            created_at=time.time(),
        )
        self._skills[sid] = sk
        self._save()
        return True, f"Saved action skill '{sk.name}' ({len(sk.steps)} steps, params={sk.parameters}).", sk

    def register_python_skill(
        self,
        name: str,
        description: str,
        python_code: str,
        app_key: str = "global",
    ) -> Tuple[bool, str, Optional[LearnedSkill]]:
        tier, reason = classify_python_script(python_code)
        if tier == SafetyTier.BLOCK:
            return False, f"Refused unsafe Python skill: {reason}", None
        sid = _slug(name)
        params = _extract_placeholders(python_code)
        sk = LearnedSkill(
            skill_id=sid,
            name=name.strip(),
            description=description.strip() or name.strip(),
            app_key=(app_key or "global").strip().lower(),
            kind="python_worker",
            parameters=params,
            python_code=python_code,
            created_at=time.time(),
        )
        self._skills[sid] = sk
        self._save()
        return True, f"Saved Python skill '{sk.name}' (safety={tier.value}, params={sk.parameters}).", sk

    def instantiate(self, skill: LearnedSkill, params: Optional[Dict[str, Any]] = None) -> LearnedSkill:
        p = params or {}
        return LearnedSkill(
            skill_id=skill.skill_id,
            name=skill.name,
            description=skill.description,
            app_key=skill.app_key,
            kind=skill.kind,
            parameters=list(skill.parameters),
            steps=_substitute_placeholders(skill.steps, p),
            python_code=_substitute_placeholders(skill.python_code, p),
            success_count=skill.success_count,
            fail_count=skill.fail_count,
            created_at=skill.created_at,
        )

    def record_outcome(self, skill_id: str, ok: bool) -> None:
        sk = self._skills.get(skill_id)
        if sk is None:
            return
        if ok:
            sk.success_count += 1
        else:
            sk.fail_count += 1
        self._save()

    def match_skill(
        self,
        goal: str,
        app_key: str = "",
        decision2: Any = None,
        jpeg_bytes: Optional[bytes] = None,
        window_title: str = "",
    ) -> Tuple[Optional[LearnedSkill], float]:
        """Match the best learned skill via 150ms Decision 2 choice (with fast keyword fallback)."""
        pool = self.list_skills(app_key)
        if not pool:
            return None, 0.0

        if decision2 is not None and jpeg_bytes and hasattr(decision2, "select_learned_skill"):
            try:
                skills_map = {s.skill_id: f"{s.name}: {s.description}" for s in pool[:200]}
                chosen_id, conf, _ = decision2.select_learned_skill(
                    jpeg_bytes=jpeg_bytes,
                    goal=goal,
                    window_title=window_title,
                    skills_map=skills_map,
                )
                if chosen_id and chosen_id in self._skills and conf >= 0.65:
                    return self._skills[chosen_id], conf
            except Exception as exc:
                logger.debug("Decision2 skill match fallback: %s", exc)

        # Deterministic keyword overlap fallback
        g_toks = set(re.findall(r"[^\W_]+", (goal or "").lower()))
        if not g_toks:
            return None, 0.0
        best_sk: Optional[LearnedSkill] = None
        best_score = 0.0
        for sk in pool:
            s_toks = set(re.findall(r"[^\W_]+", f"{sk.name} {sk.description}".lower()))
            if not s_toks:
                continue
            ov = len(g_toks & s_toks) / float(max(1, len(s_toks)))
            if ov > best_score:
                best_score = ov
                best_sk = sk
        if best_sk is not None and best_score >= 0.45:
            return best_sk, best_score
        return None, 0.0
