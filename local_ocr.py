"""v19: Local CPU OCR Grounder (~40ms, 0 API cost) using optional rapidocr-onnxruntime."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRBox:
    text: str
    left: int
    top: int
    right: int
    bottom: int
    score: float

    @property
    def center(self) -> Tuple[int, int]:
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[^\W_]+", (text or "").lower()) if len(t) >= 1}


class LocalOCRGrounder:
    """Fast local CPU OCR via optional rapidocr-onnxruntime (gracefully no-ops if not installed)."""

    def __init__(self, max_ocr_width: int = 960) -> None:
        self._engine = None
        self._checked = False
        self._available = False
        self.max_ocr_width = max(480, int(max_ocr_width))
        self._cache: Dict[str, Tuple[int, int, List[OCRBox]]] = {}

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
                self._engine = RapidOCR()
                self._available = True
                logger.info("LocalOCRGrounder: RapidOCR (ONNXRuntime CPU) initialized.")
            except Exception:
                self._available = False
        return self._available

    def _extract_boxes_cached(self, jpeg_bytes: bytes) -> Tuple[int, int, List[OCRBox]]:
        if not self.is_available() or self._engine is None or not jpeg_bytes:
            return 0, 0, []
        key = hashlib.sha1(jpeg_bytes).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
            orig_w, orig_h = img.size
            # Downscale wide frames before CPU ONNX OCR (~8s -> ~0.5s); 0..1000 norm coords stay accurate!
            if orig_w > self.max_ocr_width:
                scale = self.max_ocr_width / float(orig_w)
                img = img.resize(
                    (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
                    Image.Resampling.BILINEAR,
                )
            ow, oh = img.size
            arr = np.asarray(img)
            result, _ = self._engine(arr)
            boxes: List[OCRBox] = []
            if result:
                for item in result:
                    if not item or len(item) < 3:
                        continue
                    poly, text, score = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                    if not text or score < 0.45:
                        continue
                    xs = [int(round(pt[0])) for pt in poly]
                    ys = [int(round(pt[1])) for pt in poly]
                    boxes.append(OCRBox(text=text, left=min(xs), top=min(ys), right=max(xs), bottom=max(ys), score=score))
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (ow, oh, boxes)
            return ow, oh, boxes
        except Exception as exc:
            logger.debug("LocalOCR extract failed: %s", exc)
            return 0, 0, []

    def extract_boxes(self, jpeg_bytes: bytes) -> List[OCRBox]:
        _, _, boxes = self._extract_boxes_cached(jpeg_bytes)
        return boxes

    @staticmethod
    def match_all_target_boxes(
        boxes: List[OCRBox],
        target_label: str,
        img_w: int,
        img_h: int,
        hint_xy: Optional[Tuple[int, int]] = None,
        limit: int = 3,
    ) -> List[Tuple[int, int, str, float]]:
        """Return up to `limit` ranked OCR matches (x_norm, y_norm, matched_text, score).

        When `hint_xy` is supplied, duplicate/tied labels (e.g. multiple 'Delete' or 'Play' buttons)
        are disambiguated by proximity to the hint coordinate.
        """
        want = (target_label or "").strip().lower()
        want = re.sub(r"^(button|menuitem|tabitem|link|icon)\s*:\s*", "", want).strip()
        want_toks = _tokens(want)
        if not want or not want_toks:
            return []

        max_w = max(1, img_w)
        max_h = max(1, img_h)
        scored: List[Tuple[float, float, int, int, str, float]] = []
        for b in boxes:
            b_low = b.text.strip().lower()
            b_toks = _tokens(b_low)
            if not b_toks:
                continue
            if b_low == want:
                s = 1.0
            elif want in b_low and len(want) / float(max(1, len(b_low))) >= 0.55:
                s = 0.88
            else:
                ov = len(want_toks & b_toks) / float(max(len(want_toks), len(b_toks)))
                s = ov * 0.85
            s *= min(1.0, b.score + 0.1)
            if s < 0.62:
                continue
            cx, cy = b.center
            xn = max(0, min(1000, int(round((cx / float(max_w)) * 1000.0))))
            yn = max(0, min(1000, int(round((cy / float(max_h)) * 1000.0))))
            rank_score = s
            dist = 0.0
            if hint_xy is not None and hint_xy[0] is not None and hint_xy[1] is not None:
                dist = ((xn - int(hint_xy[0])) ** 2 + (yn - int(hint_xy[1])) ** 2) ** 0.5
                # Soft proximity bonus so identical labels near hint win cleanly without overriding strong mismatches
                rank_score += max(0.0, 0.12 * (1.0 - min(1.0, dist / 600.0)))
            scored.append((rank_score, -dist, xn, yn, b.text, round(s, 3)))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [(xn, yn, txt, raw_s) for _, _, xn, yn, txt, raw_s in scored[: max(1, limit)]]

    @staticmethod
    def match_target_box(
        boxes: List[OCRBox],
        target_label: str,
        img_w: int,
        img_h: int,
        hint_xy: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int, str, float]]:
        """Find best matching OCRBox for target_label and return (x_norm, y_norm, matched_text, score)."""
        matches = LocalOCRGrounder.match_all_target_boxes(
            boxes, target_label, img_w, img_h, hint_xy=hint_xy, limit=1
        )
        return matches[0] if matches else None

    def find_all_matches_norm(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        hint_xy: Optional[Tuple[int, int]] = None,
        limit: int = 3,
    ) -> List[Tuple[int, int, str, float]]:
        """Run cached CPU OCR on jpeg_bytes and return ranked candidate matches in 0..1000 space."""
        if not jpeg_bytes or not self.is_available():
            return []
        w, h, boxes = self._extract_boxes_cached(jpeg_bytes)
        if not w or not h or not boxes:
            return []
        return self.match_all_target_boxes(boxes, target_label, w, h, hint_xy=hint_xy, limit=limit)

    def find_text_norm(
        self,
        jpeg_bytes: bytes,
        target_label: str,
        hint_xy: Optional[Tuple[int, int]] = None,
    ) -> Optional[Tuple[int, int, str, float]]:
        """Run local OCR on jpeg_bytes and locate target_label in 0..1000 normalized coordinates."""
        matches = self.find_all_matches_norm(jpeg_bytes, target_label, hint_xy=hint_xy, limit=1)
        return matches[0] if matches else None
