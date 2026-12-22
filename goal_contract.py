"""What "done" means for a goal, as checks the agent evaluates itself in milliseconds, without a model.

Why: the agent used to judge progress by "did the action run" and judge completion by asking a model.
A script that rewrote a workbook 14 times with the grand total in the wrong row looked like 14 good steps
(exam of 2026-12-21). A checklist turns that into a precise, local signal: "D8 is empty, expected 4451".

Checks come from two places:
* the words of the request (``source="goal"``): output files, "write only ...", "write exactly this line: ...",
  "compute 451 x 31", "a 300x200 PNG", "leave it open in Paint". These are derived by code, not guessed.
* the planner (``source="planner"``), proposed once in the background: structure such as "D8 = SUM(D2:D7)".
  A planner check must be grounded in the request (its cell or text appears there).

Measured checks (a computed cell, required text, valid JSON, image size, the file itself) always block a finish.
Fuzzy ones (a window title, text on screen, "one value only") are set aside after blocking a finish that the
independent verifiers accept twice, so a misread request can never trap a run in them.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

KINDS = ("file_exists", "file_text", "xlsx_cell", "json_file", "image_file", "window_open", "screen_text")
_GOAL_FILE_RE = re.compile(r"[A-Za-z]:\\[^\s,;\"'<>|]+?\.[A-Za-z0-9]{1,8}(?=$|[\s,;\"'<>|)]|\.(?:\s|$))")
_OUTPUT_VERBS = (
    r"\b(?:to|as|into|saved?|saving|create|creating|write|writing|store|put|export|generate|output|record|make|draw|"
    r"move|copy|download)\b"
)
_INPUT_TAIL = r"\b(?:in|from|read|reading|open|opening|inside|load|of|using|look up)\s+(?:the\s+)?(?:\w+\s+)?$"
_DROP_AFTER = 2  # blocks of an otherwise accepted finish before a droppable check is set aside


def goal_files(goal: str) -> Tuple[List[Path], List[Path]]:
    """(files the goal says to read, files it says to write), judged by the clause each path sits in."""
    inputs: List[Path] = []
    outputs: List[Path] = []
    text = goal or ""
    for m in _GOAL_FILE_RE.finditer(text):
        clause = re.split(r"[.;:!?]\s|,\s*(?:and|then)\s|\band then\b|\bthen\b", text[max(0, m.start() - 120): m.start()].lower())[-1]
        path = Path(m.group(0).rstrip("."))
        if re.search(_OUTPUT_VERBS, clause):
            outputs.append(path)
        elif re.search(_INPUT_TAIL, clause):
            inputs.append(path)
    # A file the goal also says to create ("download it into X, then read X") is not a missing source.
    return [p for p in inputs if p not in outputs], list(dict.fromkeys(outputs))


# --- A tiny, safe arithmetic evaluator (for "compute 451 x 31" and spreadsheet formulas) ---------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_arith(expr: str) -> Optional[float]:
    """Value of + - * / ( ) and numbers only; None for anything else."""
    expr = (expr or "").replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", ".")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expr)
    if not re.fullmatch(r"[\d\s.+\-*/()]+", expr or "x"):
        return None
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        raise ValueError("not arithmetic")

    try:
        return ev(node)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _num_text(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.10g}"


def _digits(s: str) -> str:
    """'L'affichage est 13 981' -> '13981' ; keeps one decimal separator."""
    return re.sub(r"[\s\u00a0\u202f\u2009,']", "", s or "")


# --- Spreadsheet cells ---------------------------------------------------------------------------------
_CELL_RE = re.compile(r"\$?([A-Z]{1,3})\$?(\d{1,6})")


def _col_index(col: str) -> int:
    n = 0
    for ch in col:
        n = n * 26 + ord(ch) - 64
    return n


def _col_name(idx: int) -> str:
    out = ""
    while idx:
        idx, r = divmod(idx - 1, 26)
        out = chr(65 + r) + out
    return out


def expand_range(ref: str) -> List[str]:
    """'D2:D7' -> ['D2', ..., 'D7'] ; 'D8' -> ['D8'] (at most 2000 cells)."""
    ref = ref.replace("$", "").upper().strip()
    if ":" not in ref:
        return [ref] if _CELL_RE.fullmatch(ref) else []
    a, b = ref.split(":", 1)
    ma, mb = _CELL_RE.fullmatch(a), _CELL_RE.fullmatch(b)
    if not (ma and mb):
        return []
    c1, c2 = sorted((_col_index(ma.group(1)), _col_index(mb.group(1))))
    r1, r2 = sorted((int(ma.group(2)), int(mb.group(2))))
    cells = [f"{_col_name(c)}{r}" for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]
    return cells[:2000]


class _Sheet:
    """First worksheet of an .xlsx, with formulas evaluated for + - * / and SUM()."""

    def __init__(self, path: Path) -> None:
        from openpyxl import load_workbook

        wb = load_workbook(path, data_only=False, read_only=True)
        try:
            ws = wb.worksheets[0]
            self.cells: Dict[str, Any] = {}
            for row in ws.iter_rows(max_row=500, max_col=40):
                for c in row:
                    if c.value is not None and getattr(c, "coordinate", None):
                        self.cells[c.coordinate] = c.value
        finally:
            wb.close()

    def raw(self, ref: str) -> Any:
        return self.cells.get(ref.upper())

    def value(self, ref: str, depth: int = 0) -> Optional[float]:
        v = self.raw(ref)
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("="):
                return self.evaluate(s[1:], depth + 1)
            return safe_arith(s) if re.fullmatch(r"-?\d+(?:[.,]\d+)?", s) else None
        return None

    def evaluate(self, expr: str, depth: int = 0) -> Optional[float]:
        if depth > 6:
            return None
        failed = False

        def sum_range(m: "re.Match[str]") -> str:
            nonlocal failed
            nums: List[float] = []
            for ref in expand_range(m.group(1)):
                raw = self.raw(ref)
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    continue  # empty cells count as 0, as in Excel
                v = self.value(ref, depth)
                if v is None:
                    failed = True
                    return "0"
                nums.append(v)
            return "(" + "+".join(_num_text(v) for v in nums) + ")" if nums else "0"

        expr = re.sub(r"(?i)SUM\(\s*([A-Z$]{1,4}\d{1,6}(?::[A-Z$]{1,4}\d{1,6})?)\s*\)", sum_range, expr.upper())

        def cell(m: "re.Match[str]") -> str:
            nonlocal failed
            v = self.value(m.group(1) + m.group(2), depth)
            if v is None:
                failed = True
                return "0"
            return f"({_num_text(v)})"

        expr = _CELL_RE.sub(cell, expr)
        return None if failed else safe_arith(expr)


@dataclass
class Check:
    kind: str
    path: str = ""
    cell: str = ""      # xlsx_cell: 'D8' or a row range 'D2:D7'
    expect: str = ""    # text, regex, number, keys, '300x200', window words, or an expression like 'B{r}*C{r}'
    mode: str = ""      # file_text: single_value|equals|contains|regex ; xlsx_cell: expr|expr_plain|equals
    source: str = "goal"
    fuzzy: bool = False  # parsed from free text, so it may be misread
    blocks: int = 0
    dropped: bool = False

    @property
    def droppable(self) -> bool:
        """Fuzzy checks (a window title, text on screen, "one value") may be set aside; measured ones never are."""
        return self.kind in {"window_open", "screen_text"} or self.mode == "single_value" or self.fuzzy

    def label(self) -> str:
        name = Path(self.path).name if self.path else ""
        if self.kind == "file_exists":
            return f"{name} exists and is not empty"
        if self.kind == "file_text":
            return {
                "single_value": f"{name} holds one value only (no label or extra lines)",
                "equals": f"{name} is exactly {self.expect[:60]!r}",
                "regex": f"{name} matches /{self.expect[:40]}/",
            }.get(self.mode, f"{name} contains {self.expect[:60]!r}")
        if self.kind == "xlsx_cell":
            what = self.expect if self.mode != "equals" else repr(self.expect)
            return f"{name} {self.cell} = {what}" + (" (plain numbers)" if self.mode == "expr_plain" else "")
        if self.kind == "json_file":
            return f"{name} is a JSON object" + (f" with keys {self.expect}" if self.expect else "")
        if self.kind == "image_file":
            return f"{name} is an image" + (f" of {self.expect} pixels" if self.expect else "")
        if self.kind == "window_open":
            return f"a window showing '{self.expect}' is open"
        if self.kind == "screen_text":
            return f"the screen shows {self.expect!r}"
        return self.kind

    def key(self) -> Tuple[str, str, str, str, str]:
        return (self.kind, self.path.lower(), self.cell.upper(), self.expect, self.mode)

    def evaluate(self, snapshot: Any = None) -> Tuple[Optional[bool], str]:
        """(passed, what is there now). passed=None means "cannot tell right now" (never blocks)."""
        try:
            return getattr(self, f"_eval_{self.kind}")(snapshot)
        except Exception as exc:  # a broken check must never break a run
            return None, f"check could not run ({type(exc).__name__})"

    # --- evaluators ---
    def _text(self) -> Optional[str]:
        p = Path(self.path)
        if not p.is_file():
            return None
        return p.read_bytes()[:400_000].decode("utf-8-sig", errors="replace")

    def _eval_file_exists(self, _snap: Any) -> Tuple[Optional[bool], str]:
        p = Path(self.path)
        if not p.is_file():
            return False, "missing"
        size = p.stat().st_size
        blank = size == 0 or (size <= 8 and p.read_bytes().strip() in {b"", b"{}", b"[]", b"null", b'""'})
        return (False, f"empty ({size} bytes)") if blank else (True, f"{size} bytes")

    def _eval_file_text(self, _snap: Any) -> Tuple[Optional[bool], str]:
        text = self._text()
        if text is None:
            return False, "missing"
        body = text.strip()
        shown = repr(body[:70]) if body else "empty"
        norm = lambda s: " ".join(s.split()).casefold()  # noqa: E731
        if self.mode == "single_value":
            lines = [ln for ln in body.splitlines() if ln.strip()]
            labelled = re.match(r"^[A-Za-z][\w ]{0,24}\s*[:=]\s*\S", body) is not None
            ok = len(lines) == 1 and len(body) <= 80 and not labelled
            return ok, shown
        if self.mode == "equals":
            return norm(body) == norm(self.expect), shown
        if self.mode == "regex":
            return re.search(self.expect, body) is not None, shown
        return norm(self.expect) in norm(body), shown

    def _eval_xlsx_cell(self, _snap: Any) -> Tuple[Optional[bool], str]:
        p = Path(self.path)
        if not p.is_file():
            return False, "missing"
        sheet = _Sheet(p)
        cells = expand_range(self.cell)
        if not cells:
            return None, f"bad cell {self.cell!r}"
        start_row = int(_CELL_RE.fullmatch(cells[0]).group(2))
        for ref in cells:
            row = int(_CELL_RE.fullmatch(ref).group(2))
            raw = sheet.raw(ref)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                return False, f"{ref} is empty"
            if self.mode == "equals":
                if str(raw).strip().casefold() != self.expect.strip().casefold() and _digits(str(raw)) != _digits(self.expect):
                    return False, f"{ref} = {raw!r}"
                continue
            if self.mode == "expr_plain" and isinstance(raw, str) and raw.strip().startswith("="):
                return False, f"{ref} holds a formula ({raw[:30]}), not a plain number"
            want = sheet.evaluate(self.expect.replace("{r}", str(row)).replace("{R}", str(row)))
            got = sheet.value(ref)
            if want is None:
                return None, f"cannot compute {self.expect.replace('{r}', str(row))}"
            if got is None or abs(got - want) > max(1e-6, abs(want) * 1e-9):
                return False, f"{ref} = {raw!r}, expected {_num_text(want)}"
        span = f"{cells[0]}..{cells[-1]}" if len(cells) > 1 else cells[0]
        return True, f"{span} correct" if start_row else "correct"

    def _eval_json_file(self, _snap: Any) -> Tuple[Optional[bool], str]:
        text = self._text()
        if text is None:
            return False, "missing"
        try:
            data = json.loads(text)
        except ValueError as exc:
            return False, f"not valid JSON ({str(exc)[:50]})"
        if not isinstance(data, dict):
            return False, f"JSON is a {type(data).__name__}, not an object"
        want = [k.strip() for k in self.expect.split(",") if k.strip()]
        missing = [k for k in want if k not in data]
        return (False, f"missing keys {missing}") if missing else (True, f"{len(data)} keys")

    def _eval_image_file(self, _snap: Any) -> Tuple[Optional[bool], str]:
        p = Path(self.path)
        if not p.is_file():
            return False, "missing"
        from PIL import Image

        with Image.open(p) as im:
            size = f"{im.width}x{im.height}"
        if self.expect and size != self.expect:
            return False, f"{size} pixels"
        return True, f"{size} pixels"

    def _eval_window_open(self, snap: Any) -> Tuple[Optional[bool], str]:
        wins = list(getattr(snap, "open_windows", None) or [])
        if not wins:
            return None, "window list unavailable"
        want = self.expect.casefold()
        titles = [w.title for w in wins if not getattr(w, "is_minimized", False)]
        hit = next((t for t in titles if want in (t or "").casefold()), "")
        return (True, f"'{hit[:40]}'") if hit else (False, "no such window open")

    def _eval_screen_text(self, snap: Any) -> Tuple[Optional[bool], str]:
        if snap is None:
            return None, "no screen"
        texts = [f"{e.name} {e.value or ''}" for e in getattr(snap, "elements", []) or []]
        texts += [t[0] for t in getattr(snap, "page_text", []) or []]
        want = self.expect.strip()
        numeric = re.fullmatch(r"-?\d+(?:[.,]\d+)?", _digits(want)) is not None
        for t in texts:
            if (numeric and re.search(rf"(?<![\d]){re.escape(_digits(want))}(?![\d])", _digits(t))) or (
                not numeric and want.casefold() in t.casefold()
            ):
                return True, f"shown in {t.strip()[:40]!r}"
        return False, "not on screen"


@dataclass
class ContractState:
    passed: int
    total: int
    results: List[Tuple[Check, Optional[bool], str]]
    signature: Tuple[Any, ...]

    @property
    def failing(self) -> List[Tuple[Check, str]]:
        return [(c, obs) for c, ok, obs in self.results if ok is False and not c.dropped]

    @property
    def all_pass(self) -> bool:
        live = [r for r in self.results if not r[0].dropped]
        return bool(live) and all(ok is True for _, ok, _ in live)


@dataclass
class Contract:
    goal: str
    checks: List[Check] = field(default_factory=list)
    outputs: List[Path] = field(default_factory=list)

    # --- building ---
    @classmethod
    def from_goal(cls, goal: str) -> "Contract":
        text = goal or ""
        low = text.lower()
        _inputs, outputs = goal_files(text)
        c = cls(goal=text, outputs=outputs)
        for out in outputs:
            c.add(Check("file_exists", path=str(out)))
            ext = out.suffix.lower()
            if ext == ".json":
                c.add(Check("json_file", path=str(out)))
            if ext in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
                size = re.search(r"\b(\d{2,5})\s*[x×]\s*(\d{2,5})\s*(?:px|pixels?)\b", low)
                c.add(Check("image_file", path=str(out), expect=f"{size.group(1)}x{size.group(2)}" if size else ""))
        txt_outs = [o for o in outputs if o.suffix.lower() in {".txt", ".csv", ".md", ""}]
        if txt_outs and re.search(r"\bwrite only\b|\bonly (?:the|its|that|this|a|one)\b[^.]{0,40}\bto\b", low):
            for o in txt_outs[:1]:
                c.add(Check("file_text", path=str(o), mode="single_value"))
        exact = re.search(r"\b(?:exactly|precisely) (?:this|the following)(?: line| text| sentence)?\s*:\s*(.+)", text)
        if exact and txt_outs:
            line = re.split(
                r"(?i)(?:[.;]\s+|\s+(?:and|then)\s+)(?=(?:save|leave|then|close|press|put|write|keep)\b)|\s+[A-Za-z]:\\", exact.group(1)
            )[0].strip().strip("\"'")
            if line:
                c.add(Check("file_text", path=str(txt_outs[0]), expect=line, mode="contains", fuzzy=True))
        calc = re.search(r"\bcompute\s+([\d\s.,+\-*/x×÷()]+?\d)\s*(?:\bin\b|\bon\b|\bwith\b|\band\b|[,.;]|$)", text, re.IGNORECASE)
        if calc:
            value = safe_arith(calc.group(1))
            if value is not None:
                c.add(Check("screen_text", expect=_num_text(value)))
        if re.search(r"\b(?:leave|keep)\b[^.]{0,40}\bopen\b", low):
            names = [o.stem for o in outputs]
            if not names:
                named = re.search(r"\bfolder named ([\w.\- ]{2,60}?)(?=[.,;]|\s+(?:and|then|in|inside)\b|$)", text, re.IGNORECASE)
                names = [named.group(1).strip()] if named else []
            for n in names[:2]:
                c.add(Check("window_open", expect=n))
        return c

    def add(self, check: Check) -> bool:
        if check.kind not in KINDS or any(x.key() == check.key() for x in self.checks):
            return False
        self.checks.append(check)
        return True

    def add_planner_checks(self, specs: Iterable[Dict[str, Any]]) -> List[Check]:
        """Keep only checks grounded in the request: their file, cell or literal text appears in it.

        They are a model's reading of the request, so they count as fuzzy: one that blocks a finish the
        independent verifiers accept is set aside after two tries (see blocker)."""
        goal_low = self.goal.lower()
        added: List[Check] = []
        for s in list(specs)[:8]:
            kind = str(s.get("kind", "")).strip()
            path, cell = str(s.get("path", "")).strip(), str(s.get("cell", "")).strip().upper()
            expect, mode = str(s.get("expect", "")).strip(), str(s.get("mode", "")).strip()
            if kind not in {"file_text", "xlsx_cell", "json_file", "screen_text"}:
                continue
            if kind != "screen_text" and (not path or path.lower() not in goal_low):
                continue
            if kind == "xlsx_cell":
                if mode not in {"expr", "expr_plain", "equals"} or not cell or cell.lower() not in goal_low or not expand_range(cell):
                    continue
                if not expect:
                    continue  # "D8 = ''" would demand an empty cell
                if mode == "equals" and expect.lower() not in goal_low:
                    continue
                if mode != "equals" and not (
                    re.fullmatch(r"(?i)[\sA-Z0-9{}+\-*/().:,]+", expect) and re.search(r"(?i)[A-Z]{1,3}(?:\d+|\{r\})", expect)
                ):
                    continue  # an expression over cells, e.g. B{r}*C{r} or SUM(D2:D7)
            elif kind == "file_text":
                if mode not in {"equals", "contains"} or not expect or expect.lower() not in goal_low:
                    continue
                if expect.lower() in path.lower():
                    continue  # its own name: the model named the file, not something it must hold
                if self.outputs and not any(str(o).lower() == path.lower() for o in self.outputs):
                    continue  # a file that is only read need not hold anything new
            elif kind == "json_file":
                keys = [k.strip() for k in expect.split(",") if k.strip()]
                if any(k.lower() not in goal_low for k in keys) or "example" in goal_low:
                    continue  # keys from an example are not a requirement
            elif kind == "screen_text" and (not expect or expect.lower() not in goal_low):
                continue
            chk = Check(kind, path=path, cell=cell, expect=expect, mode=mode, source="planner", fuzzy=True)
            if self.add(chk):
                added.append(chk)
        return added

    # --- evaluating ---
    def evaluate(self, snapshot: Any = None) -> ContractState:
        results = [(c, *c.evaluate(snapshot)) for c in self.checks]
        live = [r for r in results if not r[0].dropped]
        passed = sum(1 for _, ok, _ in live if ok is True)
        sig = tuple((c.label(), ok, obs) for c, ok, obs in live) + tuple(file_signature(o) for o in self.outputs)
        return ContractState(passed=passed, total=len(live), results=results, signature=sig)

    def checklist_text(self, state: Optional[ContractState]) -> str:
        if state is None or not state.total:
            return ""
        lines = [f"CHECKLIST (checked by the agent itself just now; finish only when all pass): {state.passed}/{state.total} pass"]
        for c, ok, obs in state.results:
            if c.dropped:
                continue
            mark = "PASS" if ok else ("FAIL" if ok is False else "UNKNOWN")
            lines.append(f"- {mark}: {c.label()}" + ("" if ok else f" -> now: {obs}"))
        return "\n".join(lines)

    def blocker(self, state: ContractState) -> Optional[Tuple[Check, str]]:
        """The first failing check that stands in the way of finishing, after the drop rule."""
        for c, obs in state.failing:
            if not c.droppable:
                return c, obs
            c.blocks += 1
            if c.blocks > _DROP_AFTER:
                c.dropped = True
                logger.warning("Checklist: set aside '%s' (it blocked an otherwise verified finish %d times).", c.label(), _DROP_AFTER)
                continue
            return c, obs
        return None

    def content_checked(self, path: Path, state: ContractState) -> bool:
        """True when a passing check already proves this output's content, so a model need not read it."""
        target = str(path).lower()
        return any(
            ok is True and not c.dropped and c.path.lower() == target and c.kind in {"file_text", "xlsx_cell", "json_file", "image_file"}
            and c.mode != "single_value" and (c.kind != "json_file" or c.expect)
            for c, ok, _ in state.results
        )


def file_signature(path: Path) -> Tuple[str, str]:
    """What a file holds, ignoring save timestamps (an .xlsx is a zip whose bytes change on every save)."""
    p = Path(path)
    if not p.is_file():
        return (p.name, "missing")
    try:
        if p.suffix.lower() in {".xlsx", ".xlsm"}:
            return (p.name, hashlib.sha1(repr(sorted(_Sheet(p).cells.items())).encode()).hexdigest()[:12])
        return (p.name, hashlib.sha1(p.read_bytes()[:2_000_000]).hexdigest()[:12])
    except Exception as exc:
        return (p.name, f"unreadable {type(exc).__name__}")


PLANNER_PROMPT = (
    "Turn this request into extra checks a program can run to prove it is finished. Use ONLY these kinds:\n"
    "- xlsx_cell: path, cell ('D8' or a column range 'D2:D7'), mode 'expr' (value must equal the expression; a formula is fine) "
    "or 'expr_plain' (must be a plain number, used when the request forbids formulas) or 'equals', and expect: an expression over cells "
    "with {r} for 'this row', e.g. cell 'D2:D7' expect 'B{r}*C{r}', cell 'D8' expect 'SUM(D2:D7)'.\n"
    "- file_text: path, mode 'equals' or 'contains', expect: text copied word for word from the request.\n"
    "- json_file: path, expect: comma-separated keys the request itself names (never keys from an example).\n"
    "- screen_text: expect: text copied from the request that must be visible when done.\n"
    "Rules: every path, cell and text must appear in the request itself. Never guess a value you cannot see "
    "(no answers read from pages, no data from files). If nothing beyond the existing checks is certain, return an empty list.\n"
)
