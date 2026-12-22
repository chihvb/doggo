"""Methods the agent worked out itself, kept as small programs and used again.

A method is written down only after a run whose result was *confirmed* (success_judge, or the code check of a practice task).
Its first use is a suggestion to the planner. Once it has worked twice it is trusted: the runner starts with it straight away,
checking every step on the live screen like any other plan, and the planner is called only if something differs. A method that
fails more than it works is dropped.

The request's own values (paths, names in quotes, numbers, and names that were typed as they stand, like a person's) become
placeholders, so the method fits the next request of the same kind. A method that contains a value read during the run, instead of one from the request, is never kept: it would write the
old answer again.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from plan_program import ProgramStep, fold, outline
from run_skills import _fill, _parts, carried_answer

logger = logging.getLogger(__name__)

TRUST_AFTER = 2
MAX_SKILL_STEPS = 20
MAX_SKILLS = 300
_TEXT_FIELDS = ("target", "text", "app", "path", "only_if", "expect")


@dataclass
class ProgramSkill:
    shape: str
    steps: List[Dict[str, Any]]
    wins: int = 0
    fails: int = 0
    source: str = "task"  # task | practice
    created: float = field(default_factory=time.time)
    last: float = field(default_factory=time.time)

    @property
    def trusted(self) -> bool:
        return self.wins >= TRUST_AFTER and self.wins > 2 * self.fails

    @property
    def retired(self) -> bool:
        return self.fails >= 2 and self.fails > self.wins

    def program(self) -> List[ProgramStep]:
        return [ProgramStep(**s) for s in self.steps]


def _step_dict(rec: Any) -> Dict[str, Any]:
    st = rec.step
    d = st.model_dump(exclude={"element_id"}, exclude_defaults=True)
    d["do"] = st.do
    if rec.label:
        d["target"], d["role"] = rec.label, rec.role
    if not rec.proven:
        d.pop("expect", None)  # a sign that never showed must not be waited for next time
        if rec.state and rec.label:  # a click turns a box over, so the method must say which way it has to be
            d["expect"] = f"value:{rec.label}={rec.state.replace('now ', '')}"
    return d


def _foreign(text: str, goal: str) -> str:
    """A longer word or number in the text that the request does not contain: it was read or made up during the run."""
    g = fold(goal)
    text = _ENDING_RE.sub("", text.strip())  # the ending of a file name says nothing new
    for tok in re.findall(r"\w{3,}", fold(text)):
        if tok not in g:
            return tok
    return ""


# A name as it is typed into a field: words with a capital, a digit or an underscore. Ordinary words are not taken for values:
# "write a poem about cats" must not become a method that types "a poem about cats".
_W = r"(?:(?:[a-z]{1,2}['’])?[^\W\d_a-zà-öø-ÿ][\w.'’-]*|[\w:,./%€$-]*[\d_][\w:,./%€$-]*)"
_NAME_RE = re.compile(rf"{_W}(?:\s+(?:(?:de|da|di|du|des|la|le|van|von|der|den|el|al|bin|ben)\s+){{0,2}}{_W}){{0,4}}")
_ENDING_RE = re.compile(r"\.[A-Za-z]\w{1,4}$")


def _names_typed(goal: str, steps: Sequence[Dict[str, Any]], subs: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Names in the request that the run typed word for word, each with a placeholder, in the order of the request."""
    found: Dict[str, int] = {}
    for s in steps:
        t = _ENDING_RE.sub("", str(s.get("text") or "").strip()) if s.get("do") == "type" else ""
        if (len(t) < 2 and not t.isdigit()) or (any(t == real for real, _ in subs) and not t.isdigit()) or not _NAME_RE.fullmatch(t):
            continue
        m = re.search(rf"(?<!\w){re.escape(t)}(?!\w)", goal)
        if m:
            found[t] = m.start()
    return [(t, f"{{W{i}}}") for i, t in enumerate(sorted(found, key=lambda k: found[k]))]


def _shaped(goal: str, subs: Sequence[Tuple[str, str]]) -> str:
    """The request with its values replaced by placeholders, otherwise as written."""
    out = goal or ""
    for real, ph in sorted(subs, key=lambda s: -len(s[0])):
        if not ph.startswith("{D"):
            out = out.replace(real, ph)
    return re.sub(r"\s+", " ", out).strip()


def _names_in(shape: str, goal: str, subs: Sequence[Tuple[str, str]]) -> Optional[List[Tuple[str, str]]]:
    """The names a new request has where a method's request had its own. None if it is another request."""
    parts, seen = [], set()
    for piece in re.split(r"(\{w\d+\})", shape):
        slot = piece[1:-1] if re.fullmatch(r"\{w\d+\}", piece) else ""
        parts.append(re.escape(piece) if not slot else f"(?P={slot})" if slot in seen else f"(?P<{slot}>\\S(?:.{{0,58}}\\S)?)")
        seen.add(slot)
    m = re.fullmatch("".join(parts), _shaped(goal, subs), re.IGNORECASE)
    if m is None:
        return None
    got = [(_fill(v, subs, False), "{" + k.upper() + "}") for k, v in m.groupdict().items()]
    return got if all(_NAME_RE.fullmatch(v) for v, _ in got) else None


def _key(steps: Sequence[Dict[str, Any]]) -> List[str]:
    return [f"{s.get('do')}|{fold(str(s.get('target') or s.get('app') or '+'.join(s.get('keys', []))))}" for s in steps]


class ProgramSkills:
    def __init__(self, path: str = "") -> None:
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self.skills: List[ProgramSkill] = self._read(self.path)
        self._stamp = self._mtime()

    def _mtime(self) -> float:
        try:
            return self.path.stat().st_mtime if self.path is not None else 0.0
        except OSError:
            return 0.0

    def _refresh(self) -> None:
        """Practice may have added methods to the file since it was read: never overwrite them with an older list."""
        now = self._mtime()
        if now and now != self._stamp:
            fresh = self._read(self.path)
            if fresh:
                self.skills = fresh
            self._stamp = now

    @staticmethod
    def _read(path: Optional[Path]) -> List[ProgramSkill]:
        if path is None or not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            out = []
            for d in data if isinstance(data, list) else []:
                sk = ProgramSkill(**d)
                sk.program()  # unreadable steps raise here, not in the middle of a task
                out.append(sk)
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Saved methods unreadable, starting without them (%s).", type(exc).__name__)
            return []

    # --- learning ---
    def learn(self, goal: str, records: Sequence[Any], outputs: Sequence[Path] = (), source: str = "task") -> str:
        """Keep the method of a confirmed run. Returns "" when kept, else why not."""
        # A box that was right already belongs to the method too: next time it may not be.
        used = [r for r in records if r.ok and (not r.skipped or r.proven) and r.step.do != "wait"]
        # Steps that changed nothing were detours; typing and shortcuts often show nothing and still count.
        used = [r for r in used if r.changed or r.proven or r.step.do in {"type", "hotkey", "write_file", "run_python", "launch_app", "focus_window"}]
        if used and all(r.step.do == "run_python" for r in used):
            used = used[-1:]  # the same work done again until it was right: only the last script is the method
        if not used:
            return "nothing was done"
        if len(used) > MAX_SKILL_STEPS:
            return "too long"
        raw = [_step_dict(r) for r in used]
        for s in raw:
            if s["do"] == "type" and _foreign(s.get("text", ""), goal):
                return f"types something the request does not say ({_foreign(s['text'], goal)[:20]!r})"
            if s["do"] in {"click", "double_click", "right_click"} and not s.get("target"):
                return "a click without a named control"
            num = re.search(r"\d{3,}", s.get("target", ""))
            if num and num.group(0) not in goal:
                return f"clicks something found during the run ({num.group(0)})"
        carried = carried_answer([{"text": s.get("text", "")} for s in raw if s["do"] in {"write_file", "run_python"}], outputs, goal)
        if carried:
            return f"writes an answer it read ({carried[:20]!r}) instead of working it out"
        subs, _ = _parts(goal)
        names = _names_typed(goal, raw, subs)
        subs = [s for s in subs if not any(s[0] in n and s[1].startswith("{V") for n, _ in names)] + names  # 'bilan_267' is one name
        shape = _shaped(goal, subs).lower()
        steps = [{k: (_fill(v, subs, True) if k in _TEXT_FIELDS and isinstance(v, str) else v) for k, v in s.items()} for s in raw]
        with self._lock:
            self._refresh()
            old = next((s for s in self.skills if s.shape == shape), None)
            if old is None:
                self.skills.append(ProgramSkill(shape, steps, wins=1, source=source))
            elif SequenceMatcher(None, _key(old.steps), _key(steps)).ratio() >= 0.6:  # the same way as before
                old.wins, old.last = old.wins + 1, time.time()
                if len(steps) < len(old.steps):
                    old.steps = steps
            elif not old.trusted and len(steps) <= len(old.steps) or old.retired:
                self.skills[self.skills.index(old)] = ProgramSkill(shape, steps, wins=1, source=source)
            self.skills = sorted(self.skills, key=lambda s: s.last)[-MAX_SKILLS:]
            self._save()
        return ""

    # --- using ---
    def match(self, goal: str) -> Optional[Tuple[ProgramSkill, List[ProgramStep]]]:
        """A trusted method for exactly this kind of request, filled in with its values."""
        got = self._exact(goal)
        return got if got is not None and got[0].trusted else None

    def _exact(self, goal: str) -> Optional[Tuple[ProgramSkill, List[ProgramStep]]]:
        subs, shape = _parts(goal)
        with self._lock:
            self._refresh()
            live = [s for s in self.skills if not s.retired]
        sk = next((s for s in live if s.shape == shape), None)
        if sk is None:
            for s in live:
                names = _names_in(s.shape, goal, subs) if "{w0}" in s.shape else None
                if names is not None:
                    sk, subs = s, subs + names
                    break
        if sk is None:
            return None
        steps = self._filled(sk, subs)
        return (sk, steps) if steps is not None else None

    @staticmethod
    def _filled(sk: ProgramSkill, subs: Sequence[Tuple[str, str]]) -> Optional[List[ProgramStep]]:
        filled = [{k: (_fill(v, subs, False) if k in _TEXT_FIELDS and isinstance(v, str) else v) for k, v in s.items()} for s in sk.steps]
        if any(re.search(r"\{[PDVW]\d+(?:\|\w+)?\}", str(s.get(k, ""))) for s in filled for k in _TEXT_FIELDS):
            return None  # a value the new request does not give
        return [ProgramStep(**s) for s in filled]

    def hint(self, goal: str) -> str:
        """For the planner: a method that worked for this or a similar request, as a suggestion."""
        got = self._exact(goal)
        if got is not None:
            sk, steps = got
            return f"METHOD THAT WORKED for this kind of request ({sk.wins} of {sk.wins + sk.fails} times): {outline(steps)}"
        _, shape = _parts(goal)
        words = set(re.findall(r"\w{3,}", shape))
        best, score = None, 0.0
        with self._lock:
            for s in self.skills:
                have = set(re.findall(r"\w{3,}", s.shape))
                j = len(words & have) / len(words | have) if words | have else 0.0
                if not s.retired and j > score:
                    best, score = s, j
        if best is None or score < 0.5:
            return ""
        return f"METHOD THAT WORKED for a similar request ({best.shape[:160]!r}): {outline(best.program())}"

    def outcome(self, skill: ProgramSkill, worked: bool) -> None:
        with self._lock:
            self._refresh()
            skill = next((s for s in self.skills if s.shape == skill.shape), skill)
            skill.last = time.time()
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
            tmp.write_text(json.dumps([asdict(s) for s in self.skills], indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
            self._stamp = self._mtime()
        except OSError as exc:
            logger.warning("Methods not saved (%s).", exc)
