"""Short how-to notes for apps the planner often gets wrong, added to its prompt when that app is in front.

Each note uses the control names the app really shows (this PC's apps are in French), and says where the
drawing area is, measured on the screenshot, because the planner tends to guess it and draw beside it.
Learned 2026-12-22 from the Paint runs: drags that started left of the canvas drew nothing, and fills
clicked outside it changed nothing, for 20 steps in a row.
"""

from __future__ import annotations

import io
from typing import Any, Optional, Tuple


def canvas_box(jpeg: bytes) -> Optional[Tuple[int, int, int, int]]:
    """The drawing area of a paint program, in 0-1000 screen coordinates: the large block that differs from the
    plain workspace around it. None when there is no such block (for example, the picture fills the window)."""
    if not jpeg:
        return None
    try:
        import numpy as np
        from PIL import Image

        im = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")).astype(int)
    except Exception:
        return None
    h, w, _ = im.shape
    y0, y1 = int(h * 0.155), int(h * 0.91)  # below the ribbon, above the status bar
    x0, x1 = int(w * 0.04), int(w * 0.985)  # right of the brush-size sliders, left of the scroll bar
    band = im[y0:y1, x0:x1]
    edge = np.concatenate([band[:, :8].reshape(-1, 3), band[:, -8:].reshape(-1, 3)])
    colors, counts = np.unique(edge // 8, axis=0, return_counts=True)
    bg = colors[counts.argmax()] * 8 + 4
    differs = np.abs(band - bg).max(axis=2) > 24
    if (np.abs(edge - bg).max(axis=1) <= 24).mean() < 0.6:
        return None  # no plain workspace on both sides: the picture fills the view

    def run(frac: Any) -> Optional[Tuple[int, int]]:
        best, start = None, None
        for i, on in enumerate(list(frac > 0.5) + [False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                if best is None or i - start > best[1] - best[0]:
                    best = (start, i - 1)
                start = None
        return best

    cols = run(differs.mean(axis=0))
    if cols is None:
        return None
    rows = run(differs[:, cols[0]:cols[1] + 1].mean(axis=1))
    if rows is None or cols[1] - cols[0] < 40 or rows[1] - rows[0] < 40:
        return None
    to_x = lambda px: round((px + x0) * 1000 / w)  # noqa: E731
    to_y = lambda py: round((py + y0) * 1000 / h)  # noqa: E731
    return to_x(cols[0]), to_y(rows[0]), to_x(cols[1]), to_y(rows[1])


_PAINT = """PAINT HOW-TO. To DRAW, use action='canvas_draw' (it drives Paint's own tools for you, shape by shape):
{draw}
Plan the whole picture first, then send it in one canvas_draw (or a few, background first). Afterwards LOOK at the result:
fix what is wrong with another canvas_draw on top (or ctrl+z), then save. Use the steps below only for what canvas_draw cannot do.
Manual control names:
- Colour: click a palette swatch ('Noir', 'Blanc', 'Rouge', 'Vert', 'Orange', 'Jaune', 'Bleu indigo'...) to set 'Couleur 1', the colour every tool draws with. Exact colour: 'Modifier les couleurs' (hex box).
- Shape ('Rectangle', 'Ovale', 'Étoile à 5 branches', 'Trait', 'Triangle'...): pick it, then DRAG from one corner to the opposite corner INSIDE the canvas. A square drag box gives a circle/square. The new shape keeps handles until you press enter: press enter before the next tool or colour, or the next click moves/resizes it instead of drawing.
- Solid area: draw the outline in the colour you want, press enter, pick 'Remplissage' (the paint bucket, in Outils), then click INSIDE the closed outline. The bucket fills the whole connected area of the colour you click on, so an outline with a gap leaks into the background (then ctrl+z).
- Lines/strokes: 'Trait' for straight lines, 'Pinceaux' for free strokes; 'Taille' sets the thickness.
- Cut a shape out of another (e.g. a crescent): draw a second filled shape over the first in the background colour.
- Undo: ctrl+z. Save: ctrl+s, type the FULL path in 'Nom du fichier', press enter (PNG is the default type); then the title shows the file name.
"""


def D_HINT(ratio: float) -> str:  # noqa: N802
    return f"D*{ratio:.2f}%" if abs(ratio - 1) > 0.02 else "also D%"


def app_guide_applies(window_title: str) -> bool:
    title = (window_title or "").strip()
    return title.endswith("- Paint") or title == "Paint"


def app_guide(window_title: str, jpeg: bytes) -> str:
    """The note for the app in front, or ""."""
    if app_guide_applies(window_title):
        box = canvas_box(jpeg)
        where = "CANVAS: fills the visible work area."
        if box:
            where = (
                f"CANVAS (the picture; nothing can be drawn outside it): x_norm {box[0]}..{box[2]}, y_norm {box[1]}..{box[3]}. "
                "Every manual drag and bucket click must be inside this box."
            )
            try:
                from PIL import Image

                w, h = Image.open(io.BytesIO(jpeg)).size
                ratio = (box[2] - box[0]) * w / max(1, (box[3] - box[1]) * h)
                top = max(0.0, 50 - 100 * ratio / 3)  # a 3:2 box across the full width
                where += (
                    f" Its shape: width/height = {ratio:.2f}, so in canvas_draw a circle that is D% wide must be {D_HINT(ratio)} tall. "
                    f"A 3:2 picture such as a flag must NOT fill this canvas: across the full width it spans y {top:.0f}..{100 - top:.0f}, "
                    f"so its left half is from [0, {top:.0f}] to [50, {100 - top:.0f}] and its right half from [50, {top:.0f}] to "
                    f"[100, {100 - top:.0f}]."
                )
            except Exception:
                pass
        from paint_draw import GUIDE

        return _PAINT.replace("{draw}", GUIDE) + "\n" + where
    return ""
