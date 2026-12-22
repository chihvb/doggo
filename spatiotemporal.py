"""Spatio-Temporal Awareness Engine (<1ms overhead): TemporalClock + SpatialStateEstimator.

Gives every regime (desktop/browser 2D UI, spatial canvases, 3D worlds, and drones/robotics)
explicit awareness of:
  1. Time: wall-clock date/time, mission elapsed time, remaining budget, exact dt since last step
     (detecting pauses/cooldowns), continuous state-unchanged duration, and control cadence (Hz).
  2. Space (2D): window geometry, cursor position, last changed quadrant, and cumulative scroll depth.
  3. Space (3D): egocentric pose (x, y, z, yaw_deg, pitch_deg) via motion-gated dead-reckoning OR
     direct telemetry fusion (GPS/IMU/sim), plus live relative bearings to remembered landmarks/hazards.
"""

from __future__ import annotations

import datetime
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle into (-180.0, +180.0]."""
    a = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def _compass_label(yaw_deg: float) -> str:
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(round((yaw_deg % 360.0) / 45.0)) % 8
    return dirs[idx]


def _relative_sector(rel_deg: float) -> str:
    a = _wrap_angle_deg(rel_deg)
    if abs(a) <= 25.0:
        return "ahead"
    if 25.0 < a <= 70.0:
        return "ahead-right"
    if 70.0 < a <= 115.0:
        return "right"
    if 115.0 < a <= 155.0:
        return "behind-right"
    if -70.0 <= a < -25.0:
        return "ahead-left"
    if -115.0 <= a < -70.0:
        return "left"
    if -155.0 <= a < -115.0:
        return "behind-left"
    return "behind"


@dataclass
class TemporalClock:
    """Tracks wall-clock time, elapsed duration, action dt, pause detection, and stall duration."""

    budget_sec: Optional[float] = None
    pause_threshold_sec: float = 4.0
    started_mono: float = field(default_factory=time.monotonic)
    last_step_mono: float = field(default_factory=time.monotonic)
    last_change_mono: float = field(default_factory=time.monotonic)
    last_dt_sec: float = 0.0
    after_long_pause: bool = False
    step_count: int = 0
    _recent_dts: Deque[float] = field(default_factory=lambda: deque(maxlen=12))

    def reset(self, budget_sec: Optional[float] = None, now: Optional[float] = None) -> None:
        t = now if now is not None else time.monotonic()
        self.budget_sec = budget_sec
        self.started_mono = t
        self.last_step_mono = t
        self.last_change_mono = t
        self.last_dt_sec = 0.0
        self.after_long_pause = False
        self.step_count = 0
        self._recent_dts.clear()

    def tick(self, state_changed: bool = True, now: Optional[float] = None) -> float:
        """Advance clock by one step and return exact dt_sec since previous step."""
        t = now if now is not None else time.monotonic()
        dt = max(0.0, t - self.last_step_mono)
        self.last_step_mono = t
        self.last_dt_sec = dt
        self.after_long_pause = (self.step_count > 0 and dt >= self.pause_threshold_sec)
        if self.step_count > 0 and dt > 0.0:
            self._recent_dts.append(dt)
        self.step_count += 1
        if state_changed:
            self.last_change_mono = t
        return dt

    def elapsed_sec(self, now: Optional[float] = None) -> float:
        t = now if now is not None else time.monotonic()
        return max(0.0, t - self.started_mono)

    def unchanged_sec(self, now: Optional[float] = None) -> float:
        t = now if now is not None else time.monotonic()
        return max(0.0, t - self.last_change_mono)

    def cadence_hz(self) -> float:
        if not self._recent_dts:
            return 0.0
        avg_dt = sum(self._recent_dts) / len(self._recent_dts)
        return (1.0 / avg_dt) if avg_dt > 1e-4 else 0.0

    def to_compact_dict(self, now: Optional[float] = None, include_wall_clock: bool = True) -> Dict[str, Any]:
        t = now if now is not None else time.monotonic()
        elapsed = self.elapsed_sec(t)
        out: Dict[str, Any] = {
            "elapsed_s": round(elapsed, 1),
            "dt_s": round(self.last_dt_sec, 2),
            "unchanged_s": round(self.unchanged_sec(t), 1),
            "hz": round(self.cadence_hz(), 2),
        }
        if self.after_long_pause:
            out["after_pause"] = True
        if self.budget_sec is not None:
            out["budget_left_s"] = round(max(0.0, self.budget_sec - elapsed), 1)
        if include_wall_clock:
            dt_now = datetime.datetime.now()
            out["local_time"] = dt_now.strftime("%Y-%m-%d %H:%M:%S")
            out["weekday"] = dt_now.strftime("%A")
        return out


@dataclass
class SpatialLandmark:
    """Remembered landmark or hazard in local world coordinates."""

    label: str
    kind: str  # origin | landmark | hazard | target
    x: float
    y: float
    z: float = 0.0
    noted_at: float = field(default_factory=time.monotonic)


@dataclass
class SpatialStateEstimator:
    """Tracks persistent 2D viewport topology AND 3D egocentric pose + relative landmarks."""

    # 2D viewport topology
    window_wh: Tuple[int, int] = (1920, 1080)
    cursor_xy_norm: Tuple[int, int] = (500, 500)
    scroll_depth_units: int = 0  # 0=top, positive=scrolled down
    last_changed_quadrant: str = ""
    last_diff_ratio: float = 0.0

    # 3D egocentric pose (units ~ meters/blocks; yaw=0 faces +Y North, +yaw turns East/right)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    telemetry_grounded: bool = False

    # Calibration for vision-only 3D dead-reckoning
    px_per_deg_yaw: float = 4.0
    px_per_deg_pitch: float = 3.5
    base_move_speed: float = 3.5  # units/sec at full visual motion

    landmarks: List[SpatialLandmark] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.landmarks:
            self.landmarks.append(SpatialLandmark(label="origin", kind="origin", x=0.0, y=0.0, z=0.0))

    def reset(self) -> None:
        self.scroll_depth_units = 0
        self.last_changed_quadrant = ""
        self.last_diff_ratio = 0.0
        self.x = self.y = self.z = 0.0
        self.yaw_deg = self.pitch_deg = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.telemetry_grounded = False
        self.landmarks = [SpatialLandmark(label="origin", kind="origin", x=0.0, y=0.0, z=0.0)]

    # --- 2D Screen / Document Topology ---

    def update_2d(
        self,
        window_wh: Optional[Tuple[int, int]] = None,
        cursor_xy_norm: Optional[Tuple[int, int]] = None,
        scroll_delta: int = 0,
        changed_quadrant: str = "",
        diff_ratio: float = 0.0,
        reset_scroll: bool = False,
    ) -> None:
        if window_wh is not None:
            self.window_wh = (int(window_wh[0]), int(window_wh[1]))
        if cursor_xy_norm is not None:
            self.cursor_xy_norm = (
                max(0, min(1000, int(cursor_xy_norm[0]))),
                max(0, min(1000, int(cursor_xy_norm[1]))),
            )
        if reset_scroll:
            self.scroll_depth_units = 0
        elif scroll_delta != 0:
            # Windows wheel: negative delta scrolls down (deeper into page), positive scrolls up
            self.scroll_depth_units = max(0, self.scroll_depth_units + int(round(-scroll_delta / 120.0)))
        if changed_quadrant:
            self.last_changed_quadrant = changed_quadrant
        self.last_diff_ratio = float(diff_ratio)

    # --- 3D Egocentric Dead-Reckoning & Telemetry Fusion ---

    def integrate_3d_step(
        self,
        held_keys: List[str],
        yaw_dx: int = 0,
        pitch_dy: int = 0,
        dt_sec: float = 0.25,
        visual_motion: float = 0.05,
        jumped: bool = False,
    ) -> None:
        """Update estimated 3D pose from motor commands, gated by real visual motion so walls don't cause drift."""
        dt = max(0.01, min(2.0, float(dt_sec)))
        self.yaw_deg = _wrap_angle_deg(self.yaw_deg + (float(yaw_dx) / max(0.5, self.px_per_deg_yaw)))
        self.pitch_deg = max(-89.0, min(89.0, self.pitch_deg + (float(pitch_dy) / max(0.5, self.px_per_deg_pitch))))

        # Local body-frame move intent
        fwd = (1.0 if "w" in held_keys else 0.0) - (1.0 if "s" in held_keys else 0.0)
        stf = (1.0 if "d" in held_keys else 0.0) - (1.0 if "a" in held_keys else 0.0)
        if "ctrl" in held_keys and fwd > 0:
            fwd *= 1.35

        # Gate displacement by actual observed visual motion (prevents drifting through solid walls!)
        if (fwd != 0.0 or stf != 0.0) and visual_motion >= 0.012:
            motion_scale = min(1.0, max(0.2, visual_motion / 0.09))
            rad = math.radians(self.yaw_deg)
            # Heading yaw=0 -> (0, +1); yaw=+90 -> (+1, 0)
            sin_y, cos_y = math.sin(rad), math.cos(rad)
            wx = (fwd * sin_y + stf * cos_y) * self.base_move_speed * motion_scale
            wy = (fwd * cos_y - stf * sin_y) * self.base_move_speed * motion_scale
            self.vx, self.vy = wx, wy
            self.x += wx * dt
            self.y += wy * dt
        else:
            self.vx = 0.0
            self.vy = 0.0

        if jumped and visual_motion >= 0.012:
            self.z += 0.35

    def fuse_telemetry(self, state: Dict[str, float]) -> None:
        """Fuse exact numeric telemetry from a drone/sim/robot ActuatorAdapter."""
        self.telemetry_grounded = True
        if "x" in state:
            self.x = float(state["x"])
        if "y" in state:
            self.y = float(state["y"])
        if "z" in state:
            self.z = float(state["z"])
        if "yaw" in state:
            # Accept radians if small or degrees if explicitly yaw_deg
            self.yaw_deg = _wrap_angle_deg(math.degrees(float(state["yaw"])))
        if "yaw_deg" in state:
            self.yaw_deg = _wrap_angle_deg(float(state["yaw_deg"]))
        if "pitch_deg" in state:
            self.pitch_deg = max(-89.0, min(89.0, float(state["pitch_deg"])))
        if "v_x" in state:
            self.vx = float(state["v_x"])
        if "v_y" in state:
            self.vy = float(state["v_y"])
        if "v_z" in state:
            self.vz = float(state["v_z"])

    def record_landmark(
        self,
        label: str,
        kind: str = "landmark",
        distance_est: float = 3.0,
        rel_yaw_deg: float = 0.0,
    ) -> SpatialLandmark:
        """Store a landmark/hazard at an estimated world coordinate relative to current pose."""
        abs_yaw = math.radians(_wrap_angle_deg(self.yaw_deg + rel_yaw_deg))
        lx = self.x + math.sin(abs_yaw) * float(distance_est)
        ly = self.y + math.cos(abs_yaw) * float(distance_est)
        clean = (label or "landmark").strip()[:40]
        # Update existing landmark with same label if present
        for lm in self.landmarks:
            if lm.label.lower() == clean.lower():
                lm.x, lm.y, lm.z = lx, ly, self.z
                lm.kind = kind
                lm.noted_at = time.monotonic()
                return lm
        lm = SpatialLandmark(label=clean, kind=kind, x=lx, y=ly, z=self.z)
        self.landmarks.append(lm)
        if len(self.landmarks) > 16:
            # Preserve origin at index 0
            self.landmarks = [self.landmarks[0]] + self.landmarks[-15:]
        return lm

    def relative_bearings(self, limit: int = 4) -> List[str]:
        """Compute live egocentric distance + relative bearing to remembered landmarks."""
        out: List[Tuple[float, str]] = []
        for lm in self.landmarks:
            dx = lm.x - self.x
            dy = lm.y - self.y
            dist = math.hypot(dx, dy)
            if dist < 0.4:
                out.append((dist, f"{lm.label}: here ({dist:.1f}u)"))
                continue
            target_yaw = math.degrees(math.atan2(dx, dy))
            rel = _wrap_angle_deg(target_yaw - self.yaw_deg)
            sector = _relative_sector(rel)
            out.append((dist, f"{lm.label}[{lm.kind}]: {dist:.1f}u {sector} ({rel:+.0f}deg)"))
        out.sort(key=lambda t: t[0])
        return [s for _, s in out[:limit]]

    def to_compact_dict(self, mode: str = "2d") -> Dict[str, Any]:
        if mode == "3d":
            return {
                "pos": [round(self.x, 1), round(self.y, 1), round(self.z, 1)],
                "heading": f"{_compass_label(self.yaw_deg)}({self.yaw_deg:+.0f}deg)",
                "pitch_deg": round(self.pitch_deg, 1),
                "speed": round(math.hypot(self.vx, self.vy), 2),
                "grounded": self.telemetry_grounded,
                "landmarks": self.relative_bearings(limit=4),
            }
        return {
            "win_wh": list(self.window_wh),
            "cursor_norm": list(self.cursor_xy_norm),
            "scroll_depth": self.scroll_depth_units,
            "last_diff_quadrant": self.last_changed_quadrant or "none",
        }


@dataclass
class SpatioTemporalContext:
    """Unified time + space state bundle for Decision2Driver, RealtimeLoop, and HorizonKernel."""

    clock: TemporalClock = field(default_factory=TemporalClock)
    space: SpatialStateEstimator = field(default_factory=SpatialStateEstimator)

    def reset(self, budget_sec: Optional[float] = None) -> None:
        self.clock.reset(budget_sec=budget_sec)
        self.space.reset()

    def to_prompt_dict(self, mode: str = "2d", include_wall_clock: bool = True) -> Dict[str, Any]:
        return {
            "time": self.clock.to_compact_dict(include_wall_clock=include_wall_clock),
            "space": self.space.to_compact_dict(mode=mode),
        }
