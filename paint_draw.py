"""Draw a picture in Microsoft Paint from a list of shapes, using Paint's own tools with the real mouse.

The planner describes the picture in PERCENT of the canvas (0..100 across, 0..100 down), which it is good at,
instead of screen coordinates, which it kept getting wrong (drags that started beside the canvas drew nothing).
Every shape is still drawn by Paint: pick colours from the palette, pick the shape tool, choose solid or no fill,
drag on the canvas, then switch to the pencil so the shape is committed before the next colour change
(Paint recolours a shape that still has handles). Nothing is rendered in code or pasted.

Learned on this PC (Paint 11, French), 2026-12-22:
- 'Remplissage de la forme' -> 'Remplissage uni' fills new shapes with Couleur 2; the outline uses Couleur 1.
- 'Courbe': drag start->end, then drag from the line toward where it should bend.
- 'Taille' lists 3px, 5px, 8px for shapes.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

PALETTE = {
    "noir": "Noir", "black": "Noir", "gris": "Gris", "gray": "Gris", "grey": "Gris", "rouge foncé": "Rouge foncé",
    "dark red": "Rouge foncé", "maroon": "Rouge foncé", "rouge": "Rouge", "red": "Rouge", "orange": "Orange",
    "jaune": "Jaune", "yellow": "Jaune", "vert": "Vert", "green": "Vert", "turquoise": "Turquoise", "cyan": "Turquoise",
    "bleu indigo": "Bleu indigo", "bleu": "Bleu indigo", "blue": "Bleu indigo", "indigo": "Bleu indigo", "violet": "Violet",
    "purple": "Violet", "blanc": "Blanc", "white": "Blanc", "gris clair": "Gris clair", "light gray": "Gris clair",
    "light grey": "Gris clair", "silver": "Gris clair", "brun": "Brun", "brown": "Brun", "rose saumon": "Rose saumon",
    "pink": "Rose saumon", "rose": "Rose saumon", "or": "Or", "gold": "Or", "jaune clair": "Jaune clair",
    "light yellow": "Jaune clair", "cream": "Jaune clair", "vert clair": "Vert clair", "light green": "Vert clair",
    "lime": "Vert clair", "turquoise clair": "Turquoise clair", "light blue": "Turquoise clair", "sky blue": "Turquoise clair",
    "bleu gris": "Bleu gris", "blue gray": "Bleu gris", "blue grey": "Bleu gris", "lavande": "Lavande", "lavender": "Lavande",
}

SHAPES = {
    "rectangle": "Rectangle", "square": "Rectangle", "rounded_rectangle": "Rectangle arrondi", "ellipse": "Ovale",
    "oval": "Ovale", "circle": "Ovale", "triangle": "Triangle", "right_triangle": "Triangle rectangle", "diamond": "Losange",
    "pentagon": "Pentagone", "hexagon": "Hexagone", "star4": "Étoile à 4 branches", "star5": "Étoile à 5 branches",
    "star": "Étoile à 5 branches", "star6": "Étoile à 6 branches", "heart": "Cœur", "lightning": "Éclair",
    "arrow_right": "Flèche droite", "arrow_left": "Flèche gauche", "arrow_up": "Flèche Haut", "arrow_down": "Flèche Bas",
    "line": "Trait", "curve": "Courbe", "speech_bubble": "Bulle rectangulaire à coins arrondis", "cloud": "Pensées",
    "crescent": "Polygone",  # Paint has no crescent: its outline is clicked out with the polygon tool, then filled
}
OPEN_SIDES = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}
# Shapes drawn in a square box, as Paint does with Shift held: a circle stays round, a star or a regular polygon regular
# (2026-12-22: a star given a tall thin box came out as a squashed blot on the Algerian flag).
KEEP_SQUARE = {"circle", "square", "star", "star4", "star5", "star6", "pentagon", "hexagon"}

GUIDE = (
    "canvas_draw: draw a whole picture (or the next part of it) in Paint with ONE action. Put a JSON list in `text`; "
    "coordinates are PERCENT of the picture (x 0..100 left->right, y 0..100 top->bottom; [50, 100] is the bottom middle), never screen coordinates. Items:\n"
    '  {"shape": "rectangle|square|circle|ellipse|triangle|right_triangle|diamond|pentagon|hexagon|star4|star5|star6|heart|'
    'lightning|arrow_right|arrow_left|arrow_up|arrow_down|rounded_rectangle|line|curve|crescent", "from": [x, y], "to": [x, y], '
    '"color": "outline colour", "fill": "fill colour or none", "size": 3|5|8, "bend": [x, y] (curve only: the point the curve is pulled toward), '
    '"open": "right|left|up|down" (crescent only: the side its horns point to; its box is the box of the whole circle)}\n'
    '  {"shape": "fill", "at": [x, y], "color": "..."}   paint-bucket the connected area at that point\n'
    "  from/to are the corners of the shape's box (for a line: its two ends). Later items are drawn on top of earlier ones, "
    "so a shape in the background colour cuts into what is under it. A crescent (moon) is ONE item, "
    '{"shape": "crescent", "from": [...], "to": [...], "fill": "...", "open": "right"}; never build it from two circles: '
    "the cutting circle paints over whatever lies under it (a second colour, a stripe) and the result is a ring or a blot. "
    "Colours: black, gray, dark red, red, orange, yellow, green, turquoise, blue, purple, white, light gray, brown, pink, gold, "
    "light yellow, light green, light blue, blue gray, lavender.\n"
    "from/to are ALWAYS two opposite corners of the box around the shape, never a centre and a radius: a circle centred at "
    "[50, 50] with radius 30 is from [20, 20] to [80, 80]. Anything that belongs inside a shape needs its box inside that "
    "shape's box. Work the numbers out before writing them. Example, a snowman: "
    '[{"shape": "circle", "from": [30, 55], "to": [70, 95], "color": "black", "fill": "white"}, '
    '{"shape": "circle", "from": [38, 27], "to": [62, 57], "color": "black", "fill": "white"}, '
    '{"shape": "circle", "from": [43, 36], "to": [47, 40], "fill": "black"}, '
    '{"shape": "circle", "from": [53, 36], "to": [57, 40], "fill": "black"}, '
    '{"shape": "line", "from": [30, 70], "to": [12, 55], "color": "brown", "size": 5}] '
    "(the head's box sits on top of the body's box, the eyes' boxes are inside the head's box).\n"
    "Keep real proportions: percent of a square canvas is square, so a thing with a known shape goes in a box of that "
    "shape, not over the whole canvas. A 3:2 flag on a square canvas spans x 0..100 and y 17..83 (height = 2/3 of the "
    "width); a circle needs a square box."
)


def _repair_json(blob: str) -> Any:
    """Smaller models break JSON in a few usual ways (seen 2026-12-22 with Gemma and Nemotron): a missing comma
    between items, trailing commas, single quotes, code fences, Python literals. Mend those; failing that, keep every
    item that parses on its own, so one broken shape does not throw away the whole picture."""
    import ast

    s = blob.strip().strip("`")
    s = re.sub(r"^json\s*", "", s, flags=re.I)
    tries = [s]
    t = re.sub(r"}\s*{", "},{", s)
    t = re.sub(r"]\s*\"", "], \"", t)
    t = re.sub(r"(\d|\")\s*\n\s*\"", r"\1, \"", t)
    t = re.sub(r",\s*([\]}])", r"\1", t)
    tries.append(t)
    if "'" in t and '"' not in t:
        tries.append(t.replace("'", '"'))
    for cand in tries:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        try:
            return ast.literal_eval(cand.replace("true", "True").replace("false", "False").replace("null", "None"))
        except Exception:
            pass
    parts = []
    for obj in re.findall(r"\{[^{}]*\}", s):
        for cand in (obj, re.sub(r",\s*}", "}", obj), re.sub(r"]\s*\"", "], \"", obj)):
            try:
                parts.append(json.loads(cand))
                break
            except json.JSONDecodeError:
                continue
    return parts or None


def parse_plan(text: str) -> Tuple[List[Dict[str, Any]], str]:
    """The planner's shape list, and a problem description ("" when usable)."""
    raw = (text or "").strip()
    m = re.search(r"\[.*\]|\{.*\}", raw, re.S)
    if not m:
        return [], "canvas_draw needs a JSON list of shapes in `text`."
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        data = _repair_json(m.group(0))
        if data is None:
            return [], f"canvas_draw text is not valid JSON ({exc.msg} at {exc.pos})."
    if isinstance(data, dict):
        data = data.get("shapes") or data.get("items") or [data]
    items = [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []
    if not items:
        return [], "canvas_draw has no shapes."
    # Planners sometimes give fractions (0..1) despite the instructions: [0.5, 1] meant the bottom middle, not a
    # dot in the corner (seen 2026-12-22). When no coordinate is above 1, read them all as fractions.
    coords = [v for it in items for k in ("from", "to", "at", "bend") if isinstance(it.get(k), (list, tuple))
              for v in it[k] if isinstance(v, (int, float))]
    # Others give the 0..1000 scale the rest of their prompt uses for screen points (seen the same night): any
    # coordinate over 100 means the whole list is per mille.
    scale = 100.0 if coords and max(coords) <= 1.0 else 0.1 if coords and 100 < max(coords) <= 1000 else None
    if scale is not None:
        for it in items:
            for k in ("from", "to", "at", "bend"):
                if isinstance(it.get(k), (list, tuple)):
                    it[k] = [v * scale if isinstance(v, (int, float)) else v for v in it[k]]
    for i, it in enumerate(items, 1):
        kind = str(it.get("shape", "") or it.get("type", "")).strip().lower().replace(" ", "_").replace("-", "_")
        kind = {"ellipse_shape": "ellipse", "rect": "rectangle", "bucket": "fill", "paint_bucket": "fill", "star_5": "star5",
                "polygon": "pentagon", "arc": "curve", "moon": "crescent", "crescent_moon": "crescent"}.get(kind, kind)
        if kind not in SHAPES and kind != "fill":
            return [], f"shape {i}: unknown shape {it.get('shape')!r}; use one of {', '.join(sorted(SHAPES))} or fill."
        it["_kind_asked"] = kind
        pts = ("at",) if kind == "fill" else ("from", "to")
        for key in pts:
            p = it.get(key)
            if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p)):
                return [], f"shape {i} ({kind}): '{key}' must be [x, y] in percent of the picture."
        for key in ("color", "fill"):
            c = str(it.get(key, "") or "").strip().lower()
            if c and c not in ("none", "no", "transparent") and c not in PALETTE:
                return [], f"shape {i}: unknown colour {it.get(key)!r}; use a palette colour name."
        it["shape"] = kind
    return items, ""


def crescent_points(a: Tuple[float, float], b: Tuple[float, float], open_side: str = "right",
                    n_outer: int = 20, n_inner: int = 14) -> List[Tuple[float, float]]:
    """The outline of a crescent inside the square box a-b, horns toward `open_side`: the back of the outer circle,
    then the back of a smaller circle shifted toward the open side, walked the other way."""
    import math

    cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    R = min(abs(b[0] - a[0]), abs(b[1] - a[1])) / 2
    ux, uy = OPEN_SIDES.get(open_side, (1, 0))
    D, r = 0.35 * R, 0.8 * R
    xi = (R * R - r * r + D * D) / (2 * D)  # where the two circles cross, along the open axis from the centre
    yi = math.sqrt(max(0.0, R * R - xi * xi))
    t0, p0 = math.atan2(yi, xi), math.atan2(yi, xi - D)

    def at(ox, oy, rad, ang):  # ang 0 points to the open side
        c, s = math.cos(ang), math.sin(ang)
        return (ox + rad * (c * ux - s * uy), oy + rad * (c * uy + s * ux))

    outer = [at(cx, cy, R, t0 + (2 * math.pi - 2 * t0) * k / (n_outer - 1)) for k in range(n_outer)]
    inner = [at(cx + D * ux, cy + D * uy, r, (2 * math.pi - p0) - (2 * math.pi - 2 * p0) * k / (n_inner - 1))
             for k in range(1, n_inner - 1)]
    return outer + inner


def _square(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """The largest square box with the same centre inside the box a-b (screen pixels)."""
    cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    half = min(abs(b[0] - a[0]), abs(b[1] - a[1])) / 2
    return (int(round(cx - half)), int(round(cy - half))), (int(round(cx + half)), int(round(cy + half)))


def _swatch(name: str) -> str:
    return PALETTE.get((name or "").strip().lower(), "")


def _plain(text: str) -> str:
    return " ".join((text or "").replace("\u00a0", " ").split()).casefold()


class PaintDrawer:
    """Carries out a parsed shape list on the Paint window in front."""

    def __init__(self, bridge: Any, sender: Any, stop_check: Optional[Callable[[], bool]] = None, pause: float = 0.28) -> None:
        self.bridge = bridge
        self.sender = sender
        self.stop_check = stop_check or (lambda: False)
        self.pause = pause
        self.snap: Any = None
        self.box: Optional[Tuple[int, int, int, int]] = None  # canvas, screen pixels

    # --- what is on screen -------------------------------------------------------------
    def _look(self) -> Any:
        # The agent's usual cap on listed controls drops the last shapes (stars, heart, lightning) and menu items:
        # look with a higher cap while drawing.
        # (The UIA worker keeps its own copy of the cap, so both are raised.)
        holders = [h for h in (self.bridge, getattr(self.bridge, "_uia_worker", None)) if h is not None]
        caps = [(h, getattr(h, "max_elements", None)) for h in holders]
        try:
            for h, cap in caps:
                if isinstance(cap, int) and cap < 400:
                    h.max_elements = 400
            self.snap, _ = self.bridge.capture_snapshot()
        finally:
            for h, cap in caps:
                if isinstance(cap, int):
                    h.max_elements = cap
        return self.snap

    def _find(self, name: str, ctype: str = "", starts: bool = False, fresh: bool = False) -> Any:
        if fresh or self.snap is None:
            self._look()
        want = _plain(name)
        for e in self.snap.elements:
            got = _plain(e.name)
            if (got.startswith(want) if starts else got == want) and (not ctype or e.control_type == ctype):
                return e
        return None

    def _click_el(self, name: str, ctype: str = "", starts: bool = False, fresh: bool = False) -> bool:
        e = self._find(name, ctype, starts, fresh)
        if e is None and not fresh:
            e = self._find(name, ctype, starts, fresh=True)
        if e is None:
            return False
        b = e.bbox
        self.sender.click_mouse(int((b.left + b.right) / 2), int((b.top + b.bottom) / 2))
        time.sleep(self.pause)
        return True

    def _canvas(self) -> Optional[Tuple[int, int, int, int]]:
        from app_guides import canvas_box

        snap = self._look()
        nb = canvas_box(snap.clean_jpeg_bytes or snap.som_jpeg_bytes)
        if nb is None:
            return None
        px = lambda v, size, off: off + int(round(v / 1000.0 * size))  # noqa: E731
        return (px(nb[0], snap.width, snap.mon_left), px(nb[1], snap.height, snap.mon_top),
                px(nb[2], snap.width, snap.mon_left), px(nb[3], snap.height, snap.mon_top))

    def _pt(self, p: Any) -> Tuple[int, int]:
        l, t, r, b = self.box
        x = l + 2 + (r - l - 4) * min(100.0, max(0.0, float(p[0]))) / 100.0
        y = t + 2 + (b - t - 4) * min(100.0, max(0.0, float(p[1]))) / 100.0
        return int(round(x)), int(round(y))

    # --- the tools ---------------------------------------------------------------------
    def _commit(self) -> None:
        """Switch to the pencil: the shape in progress loses its handles, so colour clicks no longer change it."""
        self._click_el("Crayon", "Button")

    def _colours(self, outline: str, fill: str) -> List[str]:
        problems = []
        for slot, colour in (("Couleur 2", fill), ("Couleur 1", outline)):
            if not colour:
                continue
            if not self._click_el(slot, "RadioButton", starts=True) or not self._click_el(colour, "ListItem"):
                problems.append(f"could not pick {colour} as {slot}")
        return problems

    def _menu_pick(self, opener: str, item: str) -> bool:
        if not self._click_el(opener, "Button"):
            return False
        time.sleep(0.15)
        ok = self._click_el(item, "MenuItem", fresh=True)
        if not ok:
            self.sender.press_key_sequence(["esc"], interval_ms=40)
            time.sleep(self.pause)
        return ok

    def _drag(self, a: Tuple[int, int], b: Tuple[int, int]) -> None:
        self.sender.drag_mouse(a[0], a[1], b[0], b[1], duration=0.35)
        time.sleep(self.pause)

    def _star_from_lines(self, it: Dict[str, Any], colour: str) -> bool:
        """A five-pointed star from five strokes of Paint's line tool, when the star shape is out of reach."""
        import math

        self._commit()
        self._colours(colour, "")
        if not self._click_el("Trait", "ListItem"):
            return False
        (x0, y0), (x1, y1) = it["from"], it["to"]
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
        pts = [(cx + rx * math.sin(2 * math.pi * k / 5), cy - ry * math.cos(2 * math.pi * k / 5)) for k in range(5)]
        for k in range(5):
            a, b = pts[(2 * k) % 5], pts[(2 * k + 2) % 5]
            self._drag(self._pt(a), self._pt(b))
            self._commit()
            self._click_el("Trait", "ListItem")
        return True

    def _crescent(self, it: Dict[str, Any], outline: str, fill: str) -> Tuple[bool, str]:
        """A filled crescent with Paint's polygon tool: drag the first side, click each corner, click the start to close."""
        if not self._click_el("Polygone", "ListItem"):
            return False, "no 'Polygone' tool for the crescent"
        self._menu_pick("Remplissage de la forme", "Remplissage uni")
        a, b = _square(self._pt(it["from"]), self._pt(it["to"]))
        pts = [(int(round(x)), int(round(y))) for x, y in crescent_points(a, b, str(it.get("open", "right")).lower())]
        self._drag(pts[0], pts[1])
        for p in pts[2:] + [pts[0]]:
            self.sender.click_mouse(p[0], p[1])
            time.sleep(0.22)  # apart enough not to count as a double click, which would close the shape early
        time.sleep(self.pause)
        return True, ""

    def draw(self, items: List[Dict[str, Any]]) -> Tuple[bool, str]:
        self.box = self._canvas()
        if self.box is None:
            return False, "canvas_draw: could not find the Paint canvas on screen (is Paint in front and the picture visible?)."
        done, problems, fill_mode, size = [], [], None, None
        for i, it in enumerate(items, 1):
            if self.stop_check():
                problems.append("stopped")
                break
            kind = it["shape"]
            outline = _swatch(str(it.get("color", "") or ""))
            fill_c = str(it.get("fill", "") or "").strip().lower()
            fill = "" if fill_c in ("", "none", "no", "transparent") else _swatch(fill_c)
            if kind == "fill":
                self._commit()
                problems += self._colours(outline or fill, "")
                if not self._click_el("Remplissage", "Button"):
                    problems.append(f"{i}: no bucket tool")
                    continue
                x, y = self._pt(it["at"])
                self.sender.click_mouse(x, y)
                time.sleep(self.pause)
                done.append(f"fill {outline or fill} at {it['at']}")
                continue
            self._commit()
            if kind in ("line", "curve"):
                problems += self._colours(outline or fill or "Noir", "")
            else:
                problems += self._colours(outline or fill or "Noir", fill)
            if kind == "crescent":
                ok_c, why = self._crescent(it, outline or fill or "Noir", fill or outline or "Noir")
                if ok_c:
                    fill_mode = "Remplissage uni"
                    done.append(f"crescent {fill or outline} {it['from']}->{it['to']} open {it.get('open', 'right')}")
                else:
                    problems.append(f"{i}: {why}")
                continue
            if not self._click_el(SHAPES[kind], "ListItem"):
                if kind.startswith("star") and self._star_from_lines(it, outline or fill or "Noir"):
                    done.append(f"{kind} (drawn with lines) {it['from']}->{it['to']}")
                    continue
                problems.append(f"{i}: no '{SHAPES[kind]}' tool")
                continue
            if kind not in ("line", "curve"):
                want = "Remplissage uni" if fill else "Aucun remplissage"
                if want != fill_mode:
                    if self._menu_pick("Remplissage de la forme", want):
                        fill_mode = want
                    else:
                        problems.append(f"{i}: could not set '{want}'")
            want_size = it.get("size")
            if want_size and str(want_size) != size:
                if self._menu_pick("Taille", f"{int(want_size)}px"):
                    size = str(want_size)
            a, b = self._pt(it["from"]), self._pt(it["to"])
            if it.get("_kind_asked") in KEEP_SQUARE or kind in KEEP_SQUARE:
                a, b = _square(a, b)
            self._drag(a, b)
            if kind == "curve" and isinstance(it.get("bend"), (list, tuple)) and len(it["bend"]) == 2:
                mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                self._drag(mid, self._pt(it["bend"]))
            done.append(f"{kind} {outline or ''}{'/' + fill if fill else ''} {it['from']}->{it['to']}")
        self._commit()
        # problems first: notes get shortened downstream, and what went wrong is what the planner must read
        note = f"canvas_draw: drew {len(done)}/{len(items)} items in Paint"
        if problems:
            note += " PROBLEMS: " + "; ".join(problems)[:300] + "."
        note += f" Drawn: {'; '.join(done)[:400]}"
        if done and not problems:
            note += (" The picture is drawn: do not draw it again; check the screenshot and go on (save it), or draw only "
                     "what is still missing.")
        return bool(done) and not any("stopped" == p for p in problems), note
