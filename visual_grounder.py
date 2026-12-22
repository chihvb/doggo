"""v17/v19: Local CPU OCR + Optional Local UI-TARS + Generator (gemini-3.1-flash-lite) + Verifier (gemini-decision-2) Best-of-N Visual Grounder & Rolling State Compactor."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def render_candidate_boxes_jpeg(
    jpeg_bytes: bytes,
    candidates: List[Tuple[int, int]],
) -> bytes:
    """Draw high-contrast numbered target boxes [1], [2], [3] on a screenshot for Decision 2 reranking."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    colors = ["#FF00FF", "#00FFFF", "#FACC15", "#22C55E"]

    for idx, (xn, yn) in enumerate(candidates[:4], 1):
        px = max(12, min(w - 12, int(round((xn / 1000.0) * w))))
        py = max(12, min(h - 12, int(round((yn / 1000.0) * h))))
        col = colors[(idx - 1) % len(colors)]
        r = 18
        draw.rectangle([px - r, py - r, px + r, py + r], outline=col, width=3)
        draw.line([px - 8, py, px + 8, py], fill=col, width=2)
        draw.line([px, py - 8, px, py + 8], fill=col, width=2)
        # Numbered pill tag just above box
        tag_x = max(2, min(w - 28, px - 12))
        tag_y = max(2, py - r - 18)
        draw.rectangle([tag_x, tag_y, tag_x + 24, tag_y + 16], fill=col)
        draw.text((tag_x + 4, tag_y + 2), f"[{idx}]", fill="#000000")

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88)
    return out.getvalue()


def parse_coordinate_candidates(text: str) -> List[Tuple[int, int]]:
    """Parse normalized 0..1000 candidate points from JSON arrays, UI-TARS <point>x y</point>, or (x, y) tuples."""
    txt = (text or "").strip()
    if not txt:
        return []
    pts: List[Tuple[int, int]] = []

    # 1. Try JSON array [[x, y], ...]
    m = re.search(r"\[[\s\S]*\]", txt)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        x = max(0, min(1000, int(round(float(item[0])))))
                        y = max(0, min(1000, int(round(float(item[1])))))
                        pts.append((x, y))
        except Exception:
            pass

    # 2. Try UI-TARS / Qwen-VL <point>x y</point> or (x, y)
    if not pts:
        for mx, my in re.findall(r"<point>\s*(\d+(?:\.\d+)?)\s*[,\s]\s*(\d+(?:\.\d+)?)\s*</point>", txt):
            x = max(0, min(1000, int(round(float(mx)))))
            y = max(0, min(1000, int(round(float(my)))))
            pts.append((x, y))
    if not pts:
        for mx, my in re.findall(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", txt):
            x = max(0, min(1000, int(round(float(mx)))))
            y = max(0, min(1000, int(round(float(my)))))
            pts.append((x, y))

    dedup: List[Tuple[int, int]] = []
    for pt in pts:
        if all(abs(pt[0] - c[0]) + abs(pt[1] - c[1]) > 10 for c in dedup):
            dedup.append(pt)
    return dedup[:3]


class BestOfNVisualGrounder:
    """Test-time scaling for pixel grounding: Local OCR -> optional Local UI-TARS -> flash-lite (proposer) + decision-2 (verifier)."""

    def __init__(
        self,
        system2: Any,
        decision2: Any,
        local_ocr: Any = None,
        local_grounder_url: str = "",
        local_grounder_model: str = "",
    ) -> None:
        self.system2 = system2
        self.decision2 = decision2
        self.local_ocr = local_ocr
        self.local_grounder_url = (local_grounder_url or "").strip()
        self.local_grounder_model = (local_grounder_model or "").strip()

    def locate_verified_target(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        goal: str,
        window_title: str,
        hint_xy: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int, str]]:
        """Fast local OCR first (~40ms, 0 API cost), else propose up to 3 candidates and let Decision 2 pick the winner."""
        # Fast path 0: Local CPU OCR (RapidOCR ONNXRuntime, ~40ms, 0 API cost)
        # Only short-circuit on unambiguous, high-confidence matches; otherwise add OCR hits as candidates for reranking.
        candidates: List[Tuple[int, int]] = []
        if self.local_ocr is not None and target_label and jpeg_bytes:
            try:
                ocr_matches: List[Tuple[int, int, str, float]] = []
                if hasattr(self.local_ocr, "find_all_matches_norm"):
                    raw_matches = self.local_ocr.find_all_matches_norm(jpeg_bytes, target_label, hint_xy=hint_xy, limit=3)
                    if isinstance(raw_matches, list) and raw_matches:
                        ocr_matches = raw_matches
                if not ocr_matches and hasattr(self.local_ocr, "find_text_norm"):
                    try:
                        ocr_hit = self.local_ocr.find_text_norm(jpeg_bytes, target_label, hint_xy=hint_xy)
                    except TypeError:
                        ocr_hit = self.local_ocr.find_text_norm(jpeg_bytes, target_label)
                    if ocr_hit is not None:
                        ocr_matches = [ocr_hit]

                if ocr_matches:
                    top_x, top_y, top_txt, top_score = ocr_matches[0]
                    is_unique = len(ocr_matches) == 1 or (float(top_score) - float(ocr_matches[1][3]) >= 0.12)
                    has_hint = hint_xy is not None and hint_xy[0] is not None and hint_xy[1] is not None
                    if float(top_score) >= 0.88 and (is_unique or has_hint):
                        return int(top_x), int(top_y), f"local_ocr_fast('{top_txt}', score={float(top_score):.2f})"
                    for ox, oy, _, _ in ocr_matches[:2]:
                        if all(abs(int(ox) - c[0]) + abs(int(oy) - c[1]) > 18 for c in candidates):
                            candidates.append((int(ox), int(oy)))
            except Exception as exc:
                logger.debug("LocalOCR fast path skipped: %s", exc)

        if hint_xy is not None and hint_xy[0] is not None and hint_xy[1] is not None:
            hx, hy = int(hint_xy[0]), int(hint_xy[1])
            if all(abs(hx - c[0]) + abs(hy - c[1]) > 18 for c in candidates):
                candidates.append((hx, hy))

        # Propose up to 3 candidate points (Local UI-TARS/Ollama if configured, else gemini-3.1-flash-lite)
        proposed = self._propose_candidates(jpeg_bytes, target_label, goal, window_title)
        for pt in proposed:
            if all(abs(pt[0] - c[0]) + abs(pt[1] - c[1]) > 20 for c in candidates):
                candidates.append(pt)
            if len(candidates) >= 4:
                break

        if not candidates:
            return None
        if len(candidates) == 1 or self.decision2 is None:
            return candidates[0][0], candidates[0][1], "single_candidate"

        annotated = render_candidate_boxes_jpeg(jpeg_bytes, candidates)
        try:
            winner_idx, conf, lat_ms = self.decision2.rerank_visual_candidates(
                annotated_jpeg=annotated,
                target_label=target_label,
                goal=goal,
                num_candidates=len(candidates),
            )
            if winner_idx is not None and 1 <= winner_idx <= len(candidates):
                wx, wy = candidates[winner_idx - 1]
                return wx, wy, f"best_of_{len(candidates)}_verified(#{winner_idx}, conf={conf:.2f}, {lat_ms:.0f}ms)"
        except Exception as exc:
            logger.debug("Decision2 candidate rerank fallback: %s", exc)

        # Fallback to first proposer candidate
        return candidates[0][0], candidates[0][1], "proposer_fallback"

    def _propose_via_local_grounder(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        goal: str,
        window_title: str,
    ) -> List[Tuple[int, int]]:
        """Query an optional local OpenAI-compatible vision endpoint (UI-TARS-1.5-7B / Ollama / vLLM)."""
        if not self.local_grounder_url or not jpeg_bytes:
            return []
        try:
            import httpx

            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            prompt = (
                f"Active window: {window_title}\nGoal: {goal}\nTarget UI element: '{target_label}'\n"
                "Return ONLY a JSON array of up to 3 best candidate coordinates in 0..1000 normalized screen space: "
                "[[x1, y1], [x2, y2], [x3, y3]]."
            )
            payload = {
                "model": self.local_grounder_model or "ui-tars",
                "temperature": 0.1,
                "max_tokens": 120,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
            }
            resp = httpx.post(self.local_grounder_url, json=payload, timeout=8.0)
            resp.raise_for_status()
            data = resp.json()
            txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            return parse_coordinate_candidates(txt)
        except Exception as exc:
            logger.debug("Local grounder endpoint skipped: %s", exc)
            return []

    def _propose_candidates(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        goal: str,
        window_title: str,
    ) -> List[Tuple[int, int]]:
        # 1. Try optional local open-weight grounder (UI-TARS / Ollama / vLLM) first if configured
        if self.local_grounder_url:
            local_pts = self._propose_via_local_grounder(jpeg_bytes, target_label, goal, window_title)
            if local_pts:
                return local_pts

        # 2. Fallback to cloud System 2 (gemini-3.1-flash-lite)
        if self.system2 is None:
            return []
        try:
            if hasattr(self.system2, "propose_target_candidates"):
                return self.system2.propose_target_candidates(jpeg_bytes, target_label, goal, window_title)
            client = getattr(self.system2, "_client", None)
            if client is None:
                return []
            from google.genai import types
            prompt = (
                f"Active window: {window_title}\nGoal: {goal}\nTarget UI element: '{target_label}'\n"
                "Return ONLY a JSON array of up to 3 best candidate coordinates in 0..1000 normalized screen space: "
                "[[x1, y1], [x2, y2], [x3, y3]]."
            )
            resp = client.models.generate_content(
                model=getattr(self.system2, "model", "gemini-3.1-flash-lite"),
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=120),
            )
            txt = (getattr(resp, "text", "") or "").strip()
            return parse_coordinate_candidates(txt)
        except Exception as exc:
            logger.debug("Candidate proposal skipped: %s", exc)
            return []


@dataclass
class CompactWorldState:
    """Compact <120-token rolling state preventing long-horizon drift across 100+ steps."""

    goal: str = ""
    verified_milestones: List[str] = field(default_factory=list)
    files_touched: List[str] = field(default_factory=list)
    failed_approaches: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)
    last_compacted_step: int = 0

    def to_compact_text(self) -> str:
        parts = [f"GOAL: {self.goal[:100]}"]
        if self.verified_milestones:
            parts.append("DONE: " + " | ".join(self.verified_milestones[-4:]))
        if self.files_touched:
            parts.append("FILES: " + ", ".join(self.files_touched[-4:]))
        if self.failed_approaches:
            parts.append("AVOID: " + " | ".join(self.failed_approaches[-3:]))
        if self.next_steps:
            parts.append("NEXT: " + " -> ".join(self.next_steps[:3]))
        return "\n".join(parts)


class RollingStateCompactor:
    """Compacts raw attempt history every N steps into a crisp CompactWorldState (zero context rot)."""

    def __init__(self, compact_every: int = 12) -> None:
        self.compact_every = max(4, int(compact_every))
        self.state = CompactWorldState()

    def reset(self, goal: str) -> None:
        self.state = CompactWorldState(goal=(goal or "").strip())

    def record_file(self, path: str) -> None:
        p = (path or "").strip()
        if p and p not in self.state.files_touched:
            self.state.files_touched.append(p)
            self.state.files_touched = self.state.files_touched[-8:]

    def maybe_compact(
        self,
        step_count: int,
        attempts: List[str],
        force: bool = False,
    ) -> Optional[str]:
        if not force and (step_count - self.state.last_compacted_step) < self.compact_every:
            return None
        self.state.last_compacted_step = step_count

        # Fast deterministic compaction (0ms, zero API quota, never fails on 429)
        window = attempts[-self.compact_every :]
        for line in window:
            low = line.lower()
            short = line.strip()[:85]
            if "ok=false" in low or "state_changed=false" in low or "changed=false" in low or "no_effect" in low or "failed" in low:
                if short not in self.state.failed_approaches:
                    self.state.failed_approaches.append(short)
            elif "ok=true" in low and ("state_changed=true" in low or "changed=true" in low):
                if short not in self.state.verified_milestones:
                    self.state.verified_milestones.append(short)

        self.state.verified_milestones = self.state.verified_milestones[-6:]
        self.state.failed_approaches = self.state.failed_approaches[-5:]
        return self.state.to_compact_text()


# ------------------------------------------------------------------
# v21 General-Purpose Primitives:
#   1. Universal Ruled Crop & Coordinate Projection (any app/region)
#   2. Universal Viewport Pan Vector (any canvas/map/PDF/design tool)
#   3. Closed-Loop Visual Region Diff (<8ms frame-delta analysis)
#   4. SpecialistGrounder (Remote UI-TARS/GTA1 OR 2-stage coarse->fine)
# ------------------------------------------------------------------


def render_ruled_crop_jpeg(
    jpeg_bytes: bytes,
    box_norm: Tuple[int, int, int, int] = (0, 0, 1000, 1000),
    target_width: int = 960,
    grid_step: int = 100,
) -> Tuple[bytes, Tuple[int, int, int, int]]:
    """Crop ANY screen region (box_norm in 0..1000) and overlay a crisp 0..1000 ruled cyan grid.

    Major labeled gridlines every `grid_step` + faint minor lines halfway (+50).
    Returns (annotated_jpeg_bytes, crop_box_px).
    """
    from PIL import ImageFont

    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size
    x1 = max(0, min(w - 2, int(round(box_norm[0] / 1000.0 * (w - 1)))))
    y1 = max(0, min(h - 2, int(round(box_norm[1] / 1000.0 * (h - 1)))))
    x2 = max(x1 + 2, min(w, int(round(box_norm[2] / 1000.0 * w))))
    y2 = max(y1 + 2, min(h, int(round(box_norm[3] / 1000.0 * h))))
    crop = img.crop((x1, y1, x2, y2))
    cw, ch = crop.size
    scale = float(target_width) / max(1, cw)
    rw, rh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    out = crop.resize((rw, rh), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    half_step = max(25, grid_step // 2)
    for v in range(half_step, 1000, grid_step):
        gx = int(round(v / 1000.0 * (rw - 1)))
        gy = int(round(v / 1000.0 * (rh - 1)))
        draw.line([(gx, 0), (gx, rh - 1)], fill=(0, 210, 255, 52), width=1)
        draw.line([(0, gy), (rw - 1, gy)], fill=(0, 210, 255, 52), width=1)

    for v in range(grid_step, 1000, grid_step):
        gx = int(round(v / 1000.0 * (rw - 1)))
        gy = int(round(v / 1000.0 * (rh - 1)))
        draw.line([(gx, 0), (gx, rh - 1)], fill=(0, 210, 255, 110), width=1)
        draw.line([(0, gy), (rw - 1, gy)], fill=(0, 210, 255, 110), width=1)
        lbl = str(v)
        draw.rectangle([gx - 14, 2, gx + 14, 18], fill=(0, 0, 0, 175))
        draw.text((gx - 11, 2), lbl, fill=(0, 255, 255, 255), font=font)
        draw.rectangle([gx - 14, rh - 19, gx + 14, rh - 3], fill=(0, 0, 0, 175))
        draw.text((gx - 11, rh - 19), lbl, fill=(0, 255, 255, 255), font=font)
        draw.rectangle([2, gy - 8, 30, gy + 8], fill=(0, 0, 0, 175))
        draw.text((4, gy - 8), lbl, fill=(0, 255, 255, 255), font=font)
        draw.rectangle([rw - 32, gy - 8, rw - 2, gy + 8], fill=(0, 0, 0, 175))
        draw.text((rw - 29, gy - 8), lbl, fill=(0, 255, 255, 255), font=font)

    merged = Image.alpha_composite(out, overlay).convert("RGB")
    buf = io.BytesIO()
    merged.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), (x1, y1, x2, y2)


def project_crop_norm_to_screen(
    box_norm: Tuple[int, int, int, int],
    local_x: int,
    local_y: int,
) -> Tuple[int, int]:
    """Project crop-local 0..1000 coords mathematically back to exact screen 0..1000 coords."""
    x1, y1, x2, y2 = box_norm
    sx = int(round(x1 + (max(0, min(1000, int(local_x))) / 1000.0) * (x2 - x1)))
    sy = int(round(y1 + (max(0, min(1000, int(local_y))) / 1000.0) * (y2 - y1)))
    return max(0, min(1000, sx)), max(0, min(1000, sy))


def compute_viewport_pan_drag(
    box_norm: Tuple[int, int, int, int],
    pan_dir: str,
    span_ratio: float = 0.28,
    pad: int = 16,
) -> Tuple[int, int, int, int]:
    """Convert a semantic view direction ('north', 'south', 'east', 'west', diagonals) into a clamped drag vector.

    Works on any slippy canvas, map, Figma board, PDF, or spreadsheet viewport: dragging content
    OPPOSITE to `pan_dir` brings the desired direction into view while keeping the cursor inside `box_norm`.
    """
    x1, y1, x2, y2 = box_norm
    bw = max(80, x2 - x1)
    bh = max(80, y2 - y1)
    mx = (x1 + x2) // 2
    my = (y1 + y2) // 2
    r = max(0.10, min(0.42, float(span_ratio)))
    dx = int(round(bw * r))
    dy = int(round(bh * r))
    d = (pan_dir or "south").strip().lower()
    table = {
        "south": (mx, my + dy, mx, my - dy),
        "north": (mx, my - dy, mx, my + dy),
        "east": (mx + dx, my, mx - dx, my),
        "west": (mx - dx, my, mx + dx, my),
        "southeast": (mx + dx, my + dy, mx - dx, my - dy),
        "southwest": (mx - dx, my + dy, mx + dx, my - dy),
        "northeast": (mx + dx, my - dy, mx - dx, my + dy),
        "northwest": (mx - dx, my - dy, mx + dx, my + dy),
    }
    sx, sy, tx, ty = table.get(d, table["south"])
    lo_x, hi_x = min(x2 - 2, x1 + pad), max(x1 + 2, x2 - pad)
    lo_y, hi_y = min(y2 - 2, y1 + pad), max(y1 + 2, y2 - pad)
    return (
        max(lo_x, min(hi_x, sx)),
        max(lo_y, min(hi_y, sy)),
        max(lo_x, min(hi_x, tx)),
        max(lo_y, min(hi_y, ty)),
    )


@dataclass
class VisualRegionDiff:
    """Objective closed-loop visual change telemetry between pre-action and post-action frames."""

    changed_pct: float = 0.0
    dominant_quadrant: str = "none"
    changed_bbox_norm: Optional[Tuple[int, int, int, int]] = None

    def summary(self) -> str:
        if self.changed_pct < 0.15 or self.changed_bbox_norm is None:
            return "visual_diff=0.0% (no visible change)"
        x1, y1, x2, y2 = self.changed_bbox_norm
        return f"visual_diff={self.changed_pct:.1f}% in {self.dominant_quadrant} ({x1},{y1})-({x2},{y2})"


def compute_visual_region_diff(
    before_jpeg: Optional[bytes],
    after_jpeg: Optional[bytes],
    pixel_threshold: int = 18,
) -> VisualRegionDiff:
    """Compute fast (<8ms) spatial visual diff between two screenshots."""
    if not before_jpeg or not after_jpeg:
        return VisualRegionDiff()
    try:
        import numpy as np

        im1 = Image.open(io.BytesIO(before_jpeg)).convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
        im2 = Image.open(io.BytesIO(after_jpeg)).convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
        a = np.asarray(im1, dtype=np.int16)
        b = np.asarray(im2, dtype=np.int16)
        delta = np.abs(a - b).mean(axis=2)
        mask = delta > float(pixel_threshold)
        changed_px = int(mask.sum())
        total_px = int(mask.size)
        pct = (changed_px * 100.0) / max(1, total_px)
        if changed_px < 4:
            return VisualRegionDiff(changed_pct=round(pct, 2), dominant_quadrant="none", changed_bbox_norm=None)
        ys, xs = np.where(mask)
        x1 = int(round(int(xs.min()) * 1000.0 / 160.0))
        y1 = int(round(int(ys.min()) * 1000.0 / 90.0))
        x2 = int(round((int(xs.max()) + 1) * 1000.0 / 160.0))
        y2 = int(round((int(ys.max()) + 1) * 1000.0 / 90.0))
        cx = float(xs.mean()) / 160.0
        cy = float(ys.mean()) / 90.0
        if pct >= 45.0:
            quad = "full-screen"
        else:
            v_tag = "top" if cy < 0.5 else "bottom"
            h_tag = "left" if cx < 0.5 else "right"
            quad = f"{v_tag}-{h_tag}"
        return VisualRegionDiff(
            changed_pct=round(pct, 2),
            dominant_quadrant=quad,
            changed_bbox_norm=(max(0, x1), max(0, y1), min(1000, x2), min(1000, y2)),
        )
    except Exception:
        return VisualRegionDiff()


@dataclass
class GroundResult:
    """Result from SpecialistGrounder separating Planner intent from pixel localization."""

    found: bool
    x_norm: int = 500
    y_norm: int = 500
    confidence: float = 0.0
    method: str = ""
    note: str = ""


class SpecialistGrounder:
    """Dedicated pixel grounder: tries remote UI-TARS/GTA1 endpoint first, else 2-stage coarse->fine ruled grid
    powered by gemini-4-helium -> gemini-3.7-flash -> gemini-3.5-flash-lite (+ optional OpenRouter :free fallback)."""

    def __init__(
        self,
        api_key: str,
        model_chain: Tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-4-helium"),
        local_grounder_url: str = "",
        openrouter_api_key: str = "",
        openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free",
    ) -> None:
        import os

        self.api_key = api_key
        self.model_chain = model_chain
        self.local_grounder_url = (local_grounder_url or "").strip()
        self.openrouter_api_key = (openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        self.openrouter_model = (openrouter_model or os.getenv("OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free")).strip()
        self._client: Any = None
        self._local_dead = False

    def _get_genai(self) -> Tuple[Any, Any]:
        from google import genai
        from google.genai import types

        if self._client is None:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta", "timeout": 25000},
            )
        return self._client, types

    def _query_openrouter_point(
        self,
        ruled_jpeg: bytes,
        prompt: str,
        box_norm: Tuple[int, int, int, int],
    ) -> Optional[Tuple[bool, int, int, float, str]]:
        if not self.openrouter_api_key:
            return None
        try:
            import urllib.request

            b64 = base64.b64encode(ruled_jpeg).decode("ascii")
            payload = {
                "model": self.openrouter_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt + ' Respond ONLY with JSON: {"found": true/false, "x_norm": int, "y_norm": int, "confidence": float, "note": "..."}'},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 120,
            }
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "X-Title": "Doggo",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18.0) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
            txt = (raw.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
            m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
            if m:
                obj = json.loads(m.group(0))
                sx, sy = project_crop_norm_to_screen(box_norm, int(obj.get("x_norm", 500)), int(obj.get("y_norm", 500)))
                return bool(obj.get("found", False)), sx, sy, float(obj.get("confidence", 0.75)), str(obj.get("note", "openrouter"))
            pts = parse_coordinate_candidates(txt)
            if pts:
                sx, sy = project_crop_norm_to_screen(box_norm, pts[0][0], pts[0][1])
                return True, sx, sy, 0.75, "openrouter"
        except Exception as exc:
            logger.debug("OpenRouter grounder fallback skipped: %s", exc)
        return None

    def _query_ruled_point(
        self,
        jpeg_bytes: bytes,
        target_desc: str,
        box_norm: Tuple[int, int, int, int],
        stage_label: str,
    ) -> Optional[Tuple[bool, int, int, float, str]]:
        from pydantic import BaseModel, Field

        class _RuledPoint(BaseModel):
            found: bool = Field(default=False)
            x_norm: int = Field(default=500, ge=0, le=1000)
            y_norm: int = Field(default=500, ge=0, le=1000)
            confidence: float = Field(default=0.0, ge=0.0, le=1.0)
            note: str = Field(default="")

        ruled_jpeg, _ = render_ruled_crop_jpeg(jpeg_bytes, box_norm=box_norm, target_width=960, grid_step=100)
        prompt = (
            f"GROUNDING TASK ({stage_label}): Locate the exact clickable center of: {target_desc}\n"
            "Read the crisp cyan 0..1000 grid along all 4 edges (x=0 left..1000 right, y=0 top..1000 bottom; faint minor lines sit at 50, 150, ..., 950).\n"
            "Set found=true ONLY if the target is clearly visible in this image. Return crop-local (x_norm, y_norm) in 0..1000."
        )
        client, types = self._get_genai()
        for model_name in self.model_chain:
            if not model_name:
                continue
            try:
                cfg_kwargs: Dict[str, Any] = {
                    "response_mime_type": "application/json",
                    "response_schema": _RuledPoint,
                    "temperature": 0.0,
                }
                if "lite" not in model_name.lower():
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[types.Part.from_bytes(data=ruled_jpeg, mime_type="image/jpeg"), prompt],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                if resp.text:
                    pt = _RuledPoint.model_validate_json(resp.text)
                    sx, sy = project_crop_norm_to_screen(box_norm, pt.x_norm, pt.y_norm)
                    return pt.found, sx, sy, float(pt.confidence), pt.note
            except Exception as exc:
                logger.debug("SpecialistGrounder %s failed: %s", model_name, exc)
        return self._query_openrouter_point(ruled_jpeg, prompt, box_norm)

    def locate(
        self,
        jpeg_bytes: bytes,
        target_desc: str,
        region_hint: Optional[Tuple[int, int, int, int]] = None,
        refine_two_stage: bool = True,
    ) -> GroundResult:
        """Locate `target_desc` in `jpeg_bytes` using remote grounder or 2-stage coarse->fine ruled crop."""
        if not jpeg_bytes or not (target_desc or "").strip():
            return GroundResult(found=False, note="Missing screenshot or target description.")

        # 1. Remote/local UI-TARS / GTA1 / OS-Atlas endpoint (if configured & alive)
        if self.local_grounder_url and not self._local_dead:
            try:
                import urllib.request

                b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                payload = {
                    "model": "ui-tars",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"Return exact (x,y) in 0..1000 for: {target_desc}"},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        }
                    ],
                    "max_tokens": 48,
                    "temperature": 0.0,
                }
                req = urllib.request.Request(
                    self.local_grounder_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=0.6) as resp:
                    raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
                txt = (raw.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
                pts = parse_coordinate_candidates(txt)
                if pts:
                    return GroundResult(
                        found=True,
                        x_norm=pts[0][0],
                        y_norm=pts[0][1],
                        confidence=0.92,
                        method="remote_grounder",
                        note=txt[:80],
                    )
            except Exception as exc:
                self._local_dead = True
                logger.debug("Remote grounder unavailable (%s); falling back to 2-stage ruled grid.", exc)

        # 2. Stage 1 coarse ruled-grid localization
        box1 = region_hint if region_hint is not None else (0, 0, 1000, 1000)
        res1 = self._query_ruled_point(jpeg_bytes, target_desc, box1, "Stage-1 Coarse")
        if res1 is None or not res1[0]:
            return GroundResult(found=False, method="ruled_s1", note="Target not found in coarse view.")
        _, cx, cy, c_conf, c_note = res1

        # 3. Stage 2 fine zoomed 340x340 ruled crop centered on Stage-1 point
        if refine_two_stage and (box1[2] - box1[0]) > 420:
            half = 170
            fx1 = max(0, min(1000 - 2 * half, cx - half))
            fy1 = max(0, min(1000 - 2 * half, cy - half))
            box2 = (fx1, fy1, min(1000, fx1 + 2 * half), min(1000, fy1 + 2 * half))
            res2 = self._query_ruled_point(jpeg_bytes, target_desc, box2, "Stage-2 Fine Zoom")
            if res2 is not None and res2[0]:
                _, fx, fy, f_conf, f_note = res2
                return GroundResult(
                    found=True,
                    x_norm=fx,
                    y_norm=fy,
                    confidence=max(c_conf, f_conf),
                    method="ruled_2stage",
                    note=f_note or c_note,
                )

        return GroundResult(
            found=True,
            x_norm=cx,
            y_norm=cy,
            confidence=c_conf,
            method="ruled_s1",
            note=c_note,
        )
