"""Phase 3: Active System Identification (Jacobian Probing) & PD-Smoothed Continuous Control Kernel.

Provides universal, control-theoretic competence for ANY continuous dynamical interface
(drones, quadcopter sims, robotics gimbals, flight sims, 3D worlds, CAD orbits):
  - Pluggable ActuatorAdapter interface (supports Win32 MotorDaemon, MAVLink/UDP, WebSocket, Python sims)
  - ActiveSystemIDProbe: bounded reversible micro-probes that empirically discover channel->state
    mapping, axis polarity (normal vs inverted), and gain without hardcoded control bindings
  - ContinuousControlKernel: closed-loop PD damping + slew-rate limiter + deadman-neutral failsafe
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from general_critic import ControlPhysics

logger = logging.getLogger(__name__)


class ActuatorAdapter(Protocol):
    """Generic continuous control interface (Win32 3D game, MAVLink/Tello drone, or physics sim)."""

    @property
    def input_channels(self) -> List[str]:
        ...

    def read_state(self) -> Dict[str, float]:
        ...

    def apply_control(self, commands: Dict[str, float]) -> None:
        ...

    def neutral(self) -> None:
        ...


@dataclass
class EmpiricalAxisMap:
    """Empirically discovered mapping from a state variable to its primary actuator channel."""

    state_axis: str
    channel: str
    polarity: float  # +1.0 or -1.0 (sign of d(state)/d(cmd))
    gain: float  # |d(state)| / |probe_cmd|


@dataclass
class EmpiricalJacobian:
    """Complete discovered Input -> State sensitivity model for an unfamiliar dynamical system."""

    app_key: str = "unknown_sim"
    axis_maps: Dict[str, EmpiricalAxisMap] = field(default_factory=dict)  # state_axis -> map
    probes_run: int = 0
    notes: List[str] = field(default_factory=list)

    def to_control_physics(self) -> ControlPhysics:
        phys = ControlPhysics(app_key=self.app_key, pointer_lock=True)
        for ax, m in self.axis_maps.items():
            pol = "+" if m.polarity >= 0 else "-"
            phys.notes.append(f"{ax}<-{m.channel}({pol}, gain={m.gain:.3f})")
        return phys

    def summary(self) -> str:
        parts = [
            f"{ax}<-{m.channel}({'+' if m.polarity >= 0 else '-'},g={m.gain:.2f})"
            for ax, m in sorted(self.axis_maps.items())
        ]
        return f"Jacobian[{self.app_key}] probes={self.probes_run}: " + (", ".join(parts) or "uncalibrated")


class ActiveSystemIDProbe:
    """Safely identifies unknown actuator mappings, inverted axes, and gains via micro-probes."""

    def __init__(
        self,
        probe_amplitude: float = 0.18,
        probe_ticks: int = 2,
        settle_ticks: int = 2,
        min_signal: float = 1e-4,
    ) -> None:
        self.probe_amplitude = max(0.05, min(0.35, float(probe_amplitude)))
        self.probe_ticks = max(1, int(probe_ticks))
        self.settle_ticks = max(1, int(settle_ticks))
        self.min_signal = float(min_signal)

    def identify(
        self,
        adapter: ActuatorAdapter,
        state_axes: List[str],
        app_key: str = "unknown_sim",
        step_fn: Optional[Any] = None,
    ) -> EmpiricalJacobian:
        """Run bounded, reversible micro-probes on each input channel and infer the Jacobian.

        Each probe applies +amp briefly, measures d(state), then applies -amp (reversible!)
        and neutral() so the vehicle/camera stays safely near its initial hover state.
        """
        jac = EmpiricalJacobian(app_key=app_key)
        adapter.neutral()
        if step_fn is not None:
            for _ in range(self.settle_ticks):
                step_fn()

        # Matrix: sensitivity[state_axis][channel] = signed response per unit command
        sensitivity: Dict[str, Dict[str, float]] = {ax: {} for ax in state_axes}

        for ch in adapter.input_channels:
            s0 = adapter.read_state()
            cmd_pos = {c: 0.0 for c in adapter.input_channels}
            cmd_pos[ch] = self.probe_amplitude
            for _ in range(self.probe_ticks):
                adapter.apply_control(cmd_pos)
                if step_fn is not None:
                    step_fn()
            s1 = adapter.read_state()
            jac.probes_run += 1

            # Reversible counter-pulse to cancel drift and preserve safe hover
            cmd_neg = {c: 0.0 for c in adapter.input_channels}
            cmd_neg[ch] = -self.probe_amplitude
            for _ in range(self.probe_ticks):
                adapter.apply_control(cmd_neg)
                if step_fn is not None:
                    step_fn()
            adapter.neutral()
            if step_fn is not None:
                for _ in range(self.settle_ticks):
                    step_fn()

            for ax in state_axes:
                delta = float(s1.get(ax, 0.0)) - float(s0.get(ax, 0.0))
                # If velocity axis `v_<ax>` exists, blend position + velocity response for instant ID
                vel_key = f"v_{ax}"
                if vel_key in s1 and abs(delta) < self.min_signal:
                    delta = float(s1.get(vel_key, 0.0)) - float(s0.get(vel_key, 0.0))
                sensitivity[ax][ch] = delta / self.probe_amplitude

        # Greedy unique assignment of strongest channel -> state axis
        used_channels: set[str] = set()
        candidates: List[Tuple[float, str, str, float]] = []
        for ax, ch_map in sensitivity.items():
            for ch, resp in ch_map.items():
                if abs(resp) >= self.min_signal:
                    candidates.append((abs(resp), ax, ch, resp))
        candidates.sort(key=lambda t: t[0], reverse=True)

        for mag, ax, ch, resp in candidates:
            if ax in jac.axis_maps or ch in used_channels:
                continue
            used_channels.add(ch)
            jac.axis_maps[ax] = EmpiricalAxisMap(
                state_axis=ax,
                channel=ch,
                polarity=(1.0 if resp >= 0.0 else -1.0),
                gain=mag,
            )

        return jac


@dataclass
class ControlSetpoint:
    """High-level target state commanded by a VLM, HorizonKernel, or waypoint planner."""

    targets: Dict[str, float] = field(default_factory=dict)
    mode: str = "track"  # track | hover | neutral
    updated_at: float = field(default_factory=time.monotonic)


class ContinuousControlKernel:
    """Closed-loop PD setpoint tracker with slew-rate limiting and deadman-neutral failsafe."""

    def __init__(
        self,
        adapter: ActuatorAdapter,
        jacobian: EmpiricalJacobian,
        kp: float = 1.15,
        kd: float = 0.85,
        max_cmd: float = 1.0,
        max_slew: float = 0.28,
        deadman_sec: float = 0.80,
        deadband: float = 0.02,
    ) -> None:
        self.adapter = adapter
        self.jacobian = jacobian
        self.kp = float(kp)
        self.kd = float(kd)
        self.max_cmd = max(0.1, min(1.0, float(max_cmd)))
        self.max_slew = max(0.05, min(1.0, float(max_slew)))
        self.deadman_sec = max(0.1, float(deadman_sec))
        self.deadband = max(0.0, float(deadband))

        self._prev_state: Optional[Dict[str, float]] = None
        self._prev_cmds: Dict[str, float] = {ch: 0.0 for ch in adapter.input_channels}
        self._setpoint = ControlSetpoint(mode="neutral")
        self.deadman_tripped: bool = False
        self.ticks: int = 0

    def set_target(self, targets: Dict[str, float], mode: str = "track", now: Optional[float] = None) -> None:
        self._setpoint = ControlSetpoint(
            targets=dict(targets),
            mode=mode,
            updated_at=now if now is not None else time.monotonic(),
        )
        self.deadman_tripped = False

    def step(self, dt: float = 0.05, now: Optional[float] = None) -> Tuple[Dict[str, float], float]:
        """Run ONE closed-loop PD control tick. Returns (applied_commands, norm_error)."""
        t_now = now if now is not None else time.monotonic()
        self.ticks += 1

        # Deadman-neutral failsafe on stale setpoint / VLM stall / focus loss
        if self._setpoint.mode == "neutral" or (t_now - self._setpoint.updated_at) > self.deadman_sec:
            self.deadman_tripped = (self._setpoint.mode != "neutral")
            self.adapter.neutral()
            self._prev_cmds = {ch: 0.0 for ch in self.adapter.input_channels}
            return dict(self._prev_cmds), 0.0

        state = self.adapter.read_state()
        dt_safe = max(1e-3, float(dt))
        desired_cmds: Dict[str, float] = {ch: 0.0 for ch in self.adapter.input_channels}
        sq_err = 0.0

        for ax, amap in self.jacobian.axis_maps.items():
            cur = float(state.get(ax, 0.0))
            if self._setpoint.mode == "hover":
                err = 0.0
            else:
                tgt = float(self._setpoint.targets.get(ax, cur))
                err = tgt - cur
                if abs(err) < self.deadband:
                    err = 0.0
            sq_err += err * err

            # Velocity damping: prefer native telemetry v_<ax>, else finite difference
            vel_key = f"v_{ax}"
            if vel_key in state:
                vel = float(state[vel_key])
            elif self._prev_state is not None and ax in self._prev_state:
                vel = (cur - float(self._prev_state[ax])) / dt_safe
            else:
                vel = 0.0

            # Normalize by empirical gain (clamped) so control stays stable across different sensitivities
            gain_norm = max(0.25, min(4.0, amap.gain * 5.0))
            raw_u = amap.polarity * ((self.kp * err - self.kd * vel) / gain_norm)
            raw_u = max(-self.max_cmd, min(self.max_cmd, raw_u))

            # Slew-rate limiter prevents bang-bang oscillation
            prev_u = self._prev_cmds.get(amap.channel, 0.0)
            delta_u = max(-self.max_slew, min(self.max_slew, raw_u - prev_u))
            desired_cmds[amap.channel] = prev_u + delta_u

        self._prev_state = dict(state)
        self._prev_cmds = dict(desired_cmds)
        self.adapter.apply_control(desired_cmds)
        return desired_cmds, math.sqrt(sq_err)


class Win32MotorActuatorAdapter:
    """Bridges ContinuousControlKernel onto ContinuousMotorDaemon for 3D games & desktop sims."""

    def __init__(self, motor: Any, state_reader: Optional[Any] = None, yaw_scale_px: int = 240, pitch_scale_px: int = 120) -> None:
        self.motor = motor
        self.state_reader = state_reader
        self.yaw_scale_px = int(yaw_scale_px)
        self.pitch_scale_px = int(pitch_scale_px)
        self._channels = ["forward", "strafe", "yaw", "pitch"]

    @property
    def input_channels(self) -> List[str]:
        return list(self._channels)

    def read_state(self) -> Dict[str, float]:
        if self.state_reader is not None:
            return dict(self.state_reader())
        return {"forward": 0.0, "strafe": 0.0, "yaw": 0.0, "pitch": 0.0}

    def apply_control(self, commands: Dict[str, float]) -> None:
        from motor_controller import MotorCommand

        holds: set[str] = set()
        fwd = float(commands.get("forward", 0.0))
        stf = float(commands.get("strafe", 0.0))
        if fwd > 0.2:
            holds.add("w")
        elif fwd < -0.2:
            holds.add("s")
        if stf > 0.2:
            holds.add("d")
        elif stf < -0.2:
            holds.add("a")
        dx = int(round(float(commands.get("yaw", 0.0)) * self.yaw_scale_px))
        dy = int(round(float(commands.get("pitch", 0.0)) * self.pitch_scale_px))
        self.motor.apply_command(MotorCommand(hold_keys=holds, look_dx=dx, look_dy=dy, look_duration_ms=100))

    def neutral(self) -> None:
        self.motor.emergency_stop()
