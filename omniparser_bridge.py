"""OmniParser V2 + Lightweight CPU Visual Element Parser for Non-UIA/DOM Surfaces.

Provides exact clickable visual boxes (text buttons + icon regions) for canvas apps, games,
custom SVGs, Electron panels, and DirectX/OpenGL windows where Windows UIA and Browser DOM
are empty or sparse — feeding directly into Decision 2's 250-candidate `choice` head.

Backend priority (automatic, zero crashes):
  1. OMNIPARSER_URL (remote/local Microsoft OmniParser V2 HTTP server)
  2. Local ONNX model (models/omniparser_v2/icon_detect.onnx via onnxruntime)
  3. Built-in CPU CV+OCR parser (OpenCV contour icon boxes + cached RapidOCR text boxes,
     works out-of-the-box with zero extra downloads!)
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from local_ocr import LocalOCRGrounder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VisualElement:
    id: int
    label: str
    kind: str  # "text" | "icon" | "omniparser"
    x_norm: int
    y_norm: int
    w_norm: int
    h_norm: int
    score: float = 0.7

    def to_candidate_str(self) -> str:
        tag = "TXT" if self.kind == "text" else "ICON"
        lbl = (self.label or f"unlabeled {self.kind}").strip()[:48]
        return f"VIS[{tag}] {lbl} @({self.x_norm},{self.y_norm})"


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


# Loading the detector takes about a second, so all bridges in this process share one session.
_ONNX_SESSIONS: Dict[str, Any] = {}


class OmniParserBridge:
    """Unified visual element detector feeding OmniParser/CV+OCR boxes into Decision 2."""

    def __init__(
        self,
        omniparser_url: str = "",
        onnx_path: str = "models/omniparser_v2/icon_detect.onnx",
        local_ocr: Optional[LocalOCRGrounder] = None,
        enable_cv_icons: bool = True,
        max_elements: int = 45,
    ) -> None:
        self.omniparser_url = (omniparser_url or os.getenv("OMNIPARSER_URL", "")).strip()
        self.onnx_path = Path(onnx_path)
        self.local_ocr = local_ocr if local_ocr is not None else LocalOCRGrounder()
        self.enable_cv_icons = enable_cv_icons
        self.max_elements = max(8, int(max_elements))
        self._onnx_session = None
        self._onnx_checked = False
        self._url_reachable: Optional[bool] = None
        self._cache: Dict[str, List[VisualElement]] = {}

    def active_backend_name(self) -> str:
        if self.omniparser_url and self._url_reachable is not False:
            return f"http:{self.omniparser_url}"
        if self._ensure_onnx() is not None:
            return f"onnx:{self.onnx_path.name}"
        return "cv_ocr_builtin"

    def _ensure_onnx(self):
        if self._onnx_checked:
            return self._onnx_session
        self._onnx_checked = True
        if not self.onnx_path.exists():
            return None
        try:
            key = str(self.onnx_path.resolve())
            if key in _ONNX_SESSIONS:
                self._onnx_session = _ONNX_SESSIONS[key]
                return self._onnx_session
            import onnxruntime as ort  # type: ignore

            _ONNX_SESSIONS[key] = self._onnx_session = ort.InferenceSession(
                str(self.onnx_path), providers=["CPUExecutionProvider"]
            )
            logger.info("OmniParserBridge: Loaded local ONNX icon detector %s", self.onnx_path)
        except Exception as exc:
            logger.warning("OmniParserBridge: Failed to load ONNX model (%s); using CV+OCR.", exc)
            self._onnx_session = None
        return self._onnx_session

    def _parse_via_http(self, jpeg_bytes: bytes) -> List[VisualElement]:
        if not self.omniparser_url or self._url_reachable is False:
            return []
        try:
            import httpx

            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            resp = httpx.post(
                self.omniparser_url,
                json={"base64_image": b64},
                timeout=3.5,
            )
            resp.raise_for_status()
            self._url_reachable = True
            data = resp.json()
            raw_list = data.get("parsed_content_list") or data.get("elements") or []
            out: List[VisualElement] = []
            for idx, item in enumerate(raw_list[: self.max_elements], 1):
                if not isinstance(item, dict):
                    continue
                bbox = item.get("bbox") or [0, 0, 0, 0]
                if len(bbox) < 4:
                    continue
                # OmniParser V2 emits [x1, y1, x2, y2] in 0..1 float coords
                scale = 1000.0 if max(float(v) for v in bbox[:4]) <= 1.5 else 1.0
                x1, y1, x2, y2 = [int(round(float(v) * scale)) for v in bbox[:4]]
                cx = max(0, min(1000, (x1 + x2) // 2))
                cy = max(0, min(1000, (y1 + y2) // 2))
                kind = "text" if str(item.get("type", "")).lower() == "text" else "icon"
                lbl = str(item.get("content") or item.get("label") or "").strip()
                out.append(
                    VisualElement(
                        id=idx,
                        label=lbl,
                        kind=kind,
                        x_norm=cx,
                        y_norm=cy,
                        w_norm=max(1, x2 - x1),
                        h_norm=max(1, y2 - y1),
                        score=float(item.get("score", 0.85)),
                    )
                )
            return out
        except Exception as exc:
            logger.debug("OmniParser HTTP endpoint unreachable (%s); caching fallback.", exc)
            self._url_reachable = False
            return []

    def _parse_via_onnx_yolo(self, jpeg_bytes: bytes) -> List[VisualElement]:
        sess = self._ensure_onnx()
        if sess is None:
            return []
        try:
            img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
            orig_w, orig_h = img.size
            inp_meta = sess.get_inputs()[0]
            inp_name = inp_meta.name
            inp_shape = inp_meta.shape
            in_h = int(inp_shape[2]) if len(inp_shape) >= 4 and isinstance(inp_shape[2], int) else 640
            in_w = int(inp_shape[3]) if len(inp_shape) >= 4 and isinstance(inp_shape[3], int) else 640
            resized = img.resize((in_w, in_h), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
            outputs = sess.run(None, {inp_name: arr})
            if not outputs:
                return []
            preds = np.squeeze(outputs[0])
            # Support standard YOLOv8/v11 output (5, N) or (N, 5+)
            if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
                preds = preds.T
            if preds.ndim != 2 or preds.shape[1] < 5:
                return []
            # Filter confident icon boxes
            boxes_px: List[Tuple[int, int, int, int, float]] = []
            for row in preds:
                conf = float(row[4]) if preds.shape[1] == 5 else float(np.max(row[4:]))
                if conf < 0.30:
                    continue
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = max(0, int((cx - bw / 2.0) / float(in_w) * orig_w))
                y1 = max(0, int((cy - bh / 2.0) / float(in_h) * orig_h))
                x2 = min(orig_w, int((cx + bw / 2.0) / float(in_w) * orig_w))
                y2 = min(orig_h, int((cy + bh / 2.0) / float(in_h) * orig_h))
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    boxes_px.append((x1, y1, x2, y2, conf))
            boxes_px.sort(key=lambda b: b[4], reverse=True)
            kept: List[Tuple[int, int, int, int, float]] = []
            for b in boxes_px:
                if all(_iou(b[:4], k[:4]) < 0.45 for k in kept):
                    kept.append(b)
                if len(kept) >= self.max_elements:
                    break
            return [
                VisualElement(
                    id=i,
                    label=f"icon_{i}",
                    kind="icon",
                    x_norm=max(0, min(1000, int(round(((x1 + x2) / 2.0) / max(1, orig_w) * 1000.0)))),
                    y_norm=max(0, min(1000, int(round(((y1 + y2) / 2.0) / max(1, orig_h) * 1000.0)))),
                    w_norm=max(1, int(round((x2 - x1) / max(1, orig_w) * 1000.0))),
                    h_norm=max(1, int(round((y2 - y1) / max(1, orig_h) * 1000.0))),
                    score=round(conf, 3),
                )
                for i, (x1, y1, x2, y2, conf) in enumerate(kept, 1)
            ]
        except Exception as exc:
            logger.debug("OmniParser ONNX inference skipped: %s", exc)
            return []

    def _parse_via_cv_and_ocr(self, jpeg_bytes: bytes) -> List[VisualElement]:
        """Zero-download built-in CPU parser combining cached RapidOCR text boxes + OpenCV icon regions."""
        results: List[VisualElement] = []
        used_boxes: List[Tuple[int, int, int, int]] = []

        # 1. Text elements via cached RapidOCR (downscaled, fast)
        if self.local_ocr is not None and self.local_ocr.is_available():
            ow, oh, ocr_boxes = self.local_ocr._extract_boxes_cached(jpeg_bytes)
            if ow and oh:
                for b in ocr_boxes[: max(10, self.max_elements - 12)]:
                    x1 = int(round(b.left / float(ow) * 1000.0))
                    y1 = int(round(b.top / float(oh) * 1000.0))
                    x2 = int(round(b.right / float(ow) * 1000.0))
                    y2 = int(round(b.bottom / float(oh) * 1000.0))
                    used_boxes.append((x1, y1, x2, y2))
                    results.append(
                        VisualElement(
                            id=len(results) + 1,
                            label=b.text,
                            kind="text",
                            x_norm=max(0, min(1000, (x1 + x2) // 2)),
                            y_norm=max(0, min(1000, (y1 + y2) // 2)),
                            w_norm=max(1, x2 - x1),
                            h_norm=max(1, y2 - y1),
                            score=round(b.score, 3),
                        )
                    )

        # 2. Unlabeled icon/button candidates via OpenCV edge contours
        if self.enable_cv_icons and len(results) < self.max_elements:
            try:
                import cv2  # type: ignore

                img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                orig_w, orig_h = img.size
                scale = min(1.0, 960.0 / max(1, orig_w))
                sw, sh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
                arr = np.asarray(img.resize((sw, sh), Image.Resampling.BILINEAR))
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, 60, 160)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
                closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                icon_boxes: List[Tuple[int, int, int, int, int]] = []
                for c in contours:
                    x, y, w, h = cv2.boundingRect(c)
                    # Reasonable clickable button/icon size in 960px space
                    if w < 16 or h < 14 or w > 220 or h > 95:
                        continue
                    ar = w / float(max(1, h))
                    if ar < 0.45 or ar > 7.5:
                        continue
                    nx1 = int(round(x / float(sw) * 1000.0))
                    ny1 = int(round(y / float(sh) * 1000.0))
                    nx2 = int(round((x + w) / float(sw) * 1000.0))
                    ny2 = int(round((y + h) / float(sh) * 1000.0))
                    box = (nx1, ny1, nx2, ny2)
                    if any(_iou(box, ub) >= 0.35 for ub in used_boxes):
                        continue
                    icon_boxes.append((nx1, ny1, nx2, ny2, w * h))

                # Prefer compact toolbar/button boxes, dedup overlapping regions
                icon_boxes.sort(key=lambda b: (b[1] // 60, b[4]))
                for nx1, ny1, nx2, ny2, _ in icon_boxes:
                    if len(results) >= self.max_elements:
                        break
                    box = (nx1, ny1, nx2, ny2)
                    if any(_iou(box, ub) >= 0.35 for ub in used_boxes):
                        continue
                    used_boxes.append(box)
                    results.append(
                        VisualElement(
                            id=len(results) + 1,
                            label=f"region_{len(results) + 1}",
                            kind="icon",
                            x_norm=max(0, min(1000, (nx1 + nx2) // 2)),
                            y_norm=max(0, min(1000, (ny1 + ny2) // 2)),
                            w_norm=max(1, nx2 - nx1),
                            h_norm=max(1, ny2 - ny1),
                            score=0.62,
                        )
                    )
            except Exception as exc:
                logger.debug("CV icon detection skipped: %s", exc)

        return results[: self.max_elements]

    def parse(self, jpeg_bytes: bytes) -> List[VisualElement]:
        """Parse clickable text/icon visual elements from a clean screenshot (cached by SHA-1)."""
        if not jpeg_bytes:
            return []
        key = hashlib.sha1(jpeg_bytes).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        elems = self._parse_via_http(jpeg_bytes)
        if not elems:
            elems = self._parse_via_onnx_yolo(jpeg_bytes)
        if not elems:
            elems = self._parse_via_cv_and_ocr(jpeg_bytes)

        if len(self._cache) >= 8:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = elems
        return elems
