"""Skills from verified runs: a method that solved a goal is saved and replayed for the next goal of the same shape.

What is saved: only runs that really finished (the driver's own done checks passed) and that worked purely
through files (scripts, file writes, Office automation). Screen clicks are never saved: their ids belong to one
screen. The goal's paths and values become placeholders, so "add up C:\\a\\x.csv into C:\\a\\t.json" also
solves "add up D:\\b\\y.csv into D:\\b\\u.json".

Compute, don't carry: a method that writes an answer it read on screen (a value found in an output file but not
in the goal) only fits the data it saw, so it is not saved.

A replay goes through the same safety gate as any action, and its result must pass the same done checks as any
other finish. A skill that fails twice more often than it works is retired.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SKILL_ACTIONS = {"run_python", "write_file", "office_action"}
_FIELDS = ("action", "file_path", "text", "office_op")
_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|*?,;]+")


def _paths(goal: str) -> List[str]:
    out: List[str] = []
    for m in _PATH_RE.findall(goal or ""):
        p = m.rstrip(".:)]")
        if p not in out:
            out.append(p)
    return out


def _values(goal: str) -> List[str]:
    from decision2_driver import _goal_values

    return [v for v in _goal_values(goal) if len(v) >= 2]


def _parts(goal: str) -> Tuple[List[Tuple[str, str]], str]:
    """The goal's paths and values, each with its placeholder, and the goal's shape with placeholders in."""
    subs: List[Tuple[str, str]] = []
    for i, p in enumerate(_paths(goal)):
        subs.append((p, f"{{P{i}}}"))
        parent = str(Path(p).parent)
        if len(parent) > 3 and all(parent != s for s, _ in subs):
            subs.append((parent, f"{{D{i}}}"))
    for i, v in enumerate(_values(goal)):
        subs.append((v, f"{{V{i}}}"))
    shape = goal or ""
    for real, ph in sorted(subs, key=lambda s: -len(s[0])):
        if not ph.startswith("{D"):
            shape = shape.replace(real, ph)
    shape = re.sub(r"\s+", " ", shape).strip().lower()
    return subs, shape


def _variants(real: str) -> List[str]:
    """How a path may be spelled inside a script: as written, with doubled or forward slashes."""
    return list(dict.fromkeys([real, real.replace("\\", "\\\\"), real.replace("\\", "/")]))


def _fill(text: str, subs: Sequence[Tuple[str, str]], to_placeholder: bool) -> str:
    if not text:
        return text
    pairs: List[Tuple[str, str]] = []
    for real, ph in subs:
        for i, form in enumerate(_variants(real)):
            tag = ph if i == 0 else ph[:-1] + ("|esc}" if i == 1 else "|fwd}")
            pairs.append((form, tag) if to_placeholder else (tag, form))
    for a, b in sorted(pairs, key=lambda x: -len(x[0])):
        text = text.replace(a, b)
    return text


@dataclass
class RunSkill:
    shape: str
    steps: List[Dict[str, str]]
    uses: int = 0
    wins: int = 0
    fails: int = 0
    created: float = field(default_factory=time.time)

    @property
    def retired(self) -> bool:
        return self.fails >= 2 and self.fails > self.wins


def carried_answer(steps: Sequence[Dict[str, str]], outputs: Sequence[Path], goal: str) -> str:
    """A value that ended up in an output and is written literally in a step, but is not in the goal."""
    goal_low = (goal or "").lower()
    blob = "\n".join(s.get("text", "") for s in steps).lower()
    for out in outputs:
        content = _readable(out)
        if not content:
            continue
        for tok in set(re.findall(r"[A-Za-z]*\d[\w.-]*", content)):
            t = tok.lower().rstrip(".")
            if len(t) >= 3 and t not in goal_low and re.search(r"(?<![\w.])" + re.escape(t) + r"(?![\w])", blob):
                return tok
        line = content.strip().lower()
        if line and len(line) <= 80 and line in blob and line not in goal_low:
            return content.strip()
    return ""


def _readable(path: Path) -> str:
    try:
        if not path.is_file() or path.stat().st_size > 200_000:
            return ""
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            from openpyxl import load_workbook

            wb = load_workbook(path, read_only=True, data_only=False)
            ws = wb.worksheets[0]
            vals = [str(v) for row in ws.iter_rows(max_row=500, max_col=40, values_only=True) for v in row if v is not None]
            wb.close()
            return "\n".join(vals)
        if path.suffix.lower() in {".txt", ".csv", ".json", ".md", ".html", ".xml", ".log"}:
            return path.read_text(encoding="utf-8", errors="replace")[:20_000]
    except Exception:
        return ""
    return ""


class SkillBook:
    def __init__(self, path: str = "") -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.skills: List[RunSkill] = []
        if self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.skills = [RunSkill(**d) for d in data if isinstance(d, dict) and d.get("steps")]
            except Exception as exc:
                logger.warning("Skills file unreadable, starting fresh (%s).", type(exc).__name__)

    # --- saving ---
    def learn(self, goal: str, actions: Sequence[Tuple[Any, bool]], outputs: Sequence[Path]) -> str:
        """Save the successful file-only method of a finished run. Returns why it was not saved, or ""."""
        kept = [a for a, ok in actions if ok]
        if not kept:
            return "no actions"
        if any((getattr(a, "action", "") or "").lower() not in SKILL_ACTIONS for a in kept):
            return "used the screen"
        if not outputs:
            return "no output files"
        subs, shape = _parts(goal)
        if not any(ph.startswith("{P") for _, ph in subs):
            return "no paths in the goal"
        raw = [{k: str(getattr(a, k, "") or "") for k in _FIELDS} for a in kept]
        carried = carried_answer(raw, outputs, goal)
        if carried:
            return f"writes an answer it read ({carried[:20]!r}) instead of computing it"
        steps = [{k: (_fill(v, subs, True) if k in {"file_path", "text"} else v) for k, v in s.items()} for s in raw]
        with self._lock:
            old = next((s for s in self.skills if s.shape == shape), None)
            if old is not None and not old.retired and old.wins >= 1:
                return "already known"
            if old is not None:
                self.skills.remove(old)
            self.skills.append(RunSkill(shape=shape, steps=steps, wins=1))
            self._save()
        return ""

    # --- using ---
    def match(self, goal: str) -> Optional[Tuple[RunSkill, List[Dict[str, str]]]]:
        subs, shape = _parts(goal)
        with self._lock:
            sk = next((s for s in self.skills if s.shape == shape and not s.retired), None)
        if sk is None:
            return None
        steps = [{k: (_fill(v, subs, False) if k in {"file_path", "text"} else v) for k, v in s.items()} for s in sk.steps]
        if any(re.search(r"\{[PDV]\d+(?:\|\w+)?\}", s.get("text", "") + s.get("file_path", "")) for s in steps):
            return None  # a placeholder the new goal cannot fill
        return sk, steps

    def outcome(self, skill: RunSkill, worked: bool) -> None:
        with self._lock:
            skill.uses += 1
            if worked:
                skill.wins += 1
            else:
                skill.fails += 1
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(s) for s in self.skills], indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as exc:
            logger.debug("Skills not saved (%s).", exc)
