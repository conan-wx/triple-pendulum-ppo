"""Device-independent command gate for offline replay and controller prototyping.

No GPIO, serial, bus, motor scaling, physical watchdog, or drive output.
drive_enable=True means only that this software model would permit a command.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Sequence


OBSERVATION_FIELDS = (
    "x_m", "q1_rad", "q2_rad", "q3_rad",
    "dx_m_s", "dq1_rad_s", "dq2_rad_s", "dq3_rad_s",
)


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class Limits:
    """Explicit configuration only; values must come from the target rig."""
    abs_observation: tuple[float, ...]
    max_link_tilt_rad: float
    max_link_tilt_rate_rad_s: float
    abs_action_max: float
    slew_per_s: float
    max_sample_age_s: float
    max_tick_gap_s: float
    max_sensor_skew_s: float

    def __post_init__(self) -> None:
        caps = tuple(self.abs_observation)
        object.__setattr__(self, "abs_observation", caps)
        if len(caps) != len(OBSERVATION_FIELDS):
            raise ValueError("need eight observation limits")
        scalars = (
            *caps, self.max_link_tilt_rad, self.max_link_tilt_rate_rad_s,
            self.abs_action_max, self.slew_per_s, self.max_sample_age_s,
            self.max_tick_gap_s, self.max_sensor_skew_s,
        )
        if any(not _finite(value) or value <= 0 for value in scalars):
            raise ValueError("limits must all be finite and positive")
        if self.abs_action_max > 1:
            raise ValueError("normalized action limit must be <= 1")
        if self.max_sensor_skew_s > self.max_sample_age_s:
            raise ValueError("sensor skew cap must not exceed sample age cap")


@dataclass(frozen=True)
class Snapshot:
    """One fused observation; stamp the oldest contributing channel."""
    sequence: int
    time_s: float
    sensor_skew_s: float
    observation: Sequence[float]


@dataclass(frozen=True)
class Interlocks:
    """Software copies of independently enforced safety signals."""
    estop_released: bool
    guard_closed: bool
    hardware_permit: bool
    homed: bool


class State(str, Enum):
    DISARMED = "disarmed"
    ARMED = "armed"
    FAULTED = "faulted"


@dataclass(frozen=True)
class Decision:
    state: State
    drive_enable: bool
    action: float
    reason: str


class CommandGate:
    """Conservative, latched, single-threaded state machine; offline only."""

    def __init__(self, limits: Limits) -> None:
        self._limits = limits
        self._state = State.DISARMED
        self._reason = "startup_disabled"
        self._last_t: float | None = None
        self._last_sample_t: float | None = None
        self._last_sequence: int | None = None
        self._last_action = 0.0

    @property
    def decision(self) -> Decision:
        """Status is never permission to reuse the previous command."""
        return Decision(self._state, False, 0.0, self._reason)

    def _fault(self, reason: str) -> Decision:
        self._state, self._reason = State.FAULTED, reason
        self._last_action = 0.0
        return self.decision

    def disarm(self) -> Decision:
        if self._state is not State.FAULTED:
            self._state, self._reason = State.DISARMED, "operator_disabled"
            self._last_action = 0.0
        return self.decision

    def reset(self, *, manual_ack: bool, drive_disabled: bool) -> Decision:
        """Clear a latch to DISARMED only; does not arm or energize."""
        if self._state is State.ARMED:
            return self._fault("reset_while_armed")
        if self._state is State.FAULTED and manual_ack is True and drive_disabled is True:
            self._state, self._reason = State.DISARMED, "reset_disabled"
            self._last_t = self._last_sample_t = self._last_sequence = None
        return self.decision

    def _bad_input(self, now_s: float, sample: Snapshot, interlocks: Interlocks) -> str | None:
        if not isinstance(interlocks, Interlocks):
            return "invalid_interlock_record"
        for name in ("estop_released", "guard_closed", "hardware_permit", "homed"):
            if getattr(interlocks, name) is not True:
                return f"interlock:{name}"
        if not _finite(now_s) or now_s < 0:
            return "invalid_clock"
        if not isinstance(sample, Snapshot):
            return "invalid_snapshot"
        if type(sample.sequence) is not int or sample.sequence < 0:
            return "invalid_sequence"
        if not _finite(sample.time_s) or not 0 <= sample.time_s <= now_s:
            return "invalid_sample_clock"
        if now_s - sample.time_s > self._limits.max_sample_age_s:
            return "stale_sample"
        if not _finite(sample.sensor_skew_s) or not (
            0 <= sample.sensor_skew_s <= self._limits.max_sensor_skew_s
            and sample.sensor_skew_s <= now_s - sample.time_s
        ):
            return "invalid_or_excess_sensor_skew"
        if not isinstance(sample.observation, (tuple, list)) or len(sample.observation) != 8:
            return "invalid_observation_shape"
        for name, value, cap in zip(
            OBSERVATION_FIELDS, sample.observation, self._limits.abs_observation, strict=True
        ):
            if not _finite(value):
                return f"nonfinite:{name}"
            if abs(value) >= cap:
                return f"observation_limit:{name}"
        tilt = tilt_rate = 0.0
        for index in range(1, 4):
            tilt += float(sample.observation[index])
            tilt_rate += float(sample.observation[4 + index])
            if abs(tilt) >= self._limits.max_link_tilt_rad:
                return f"absolute_link_tilt_limit:{index}"
            if abs(tilt_rate) >= self._limits.max_link_tilt_rate_rad_s:
                return f"absolute_link_tilt_rate_limit:{index}"
        return None

    def _store_snapshot(self, now_s: float, sample: Snapshot) -> None:
        self._last_t, self._last_sample_t, self._last_sequence = (
            float(now_s), float(sample.time_s), sample.sequence
        )

    def arm(
        self, now_s: float, sample: Snapshot, interlocks: Interlocks, *, manual_request: bool
    ) -> Decision:
        if self._state is State.FAULTED:
            return self.decision
        if self._state is State.ARMED:
            return self._fault("duplicate_arm")
        if manual_request is not True:
            return self.decision
        reason = self._bad_input(now_s, sample, interlocks)
        if reason:
            return self._fault(reason)
        self._store_snapshot(now_s, sample)
        self._last_action = 0.0
        self._state, self._reason = State.ARMED, "armed_waiting_for_fresh_tick"
        return self.decision

    def tick(
        self, now_s: float, sample: Snapshot, interlocks: Interlocks, requested_action: float
    ) -> Decision:
        if self._state is not State.ARMED:
            return self.decision
        reason = self._bad_input(now_s, sample, interlocks)
        if reason:
            return self._fault(reason)
        if self._last_t is None or self._last_sample_t is None or self._last_sequence is None:
            return self._fault("missing_arm_snapshot")
        elapsed = now_s - self._last_t
        if elapsed <= 0 or sample.time_s <= self._last_sample_t:
            return self._fault("nonmonotonic_clock")
        if elapsed > self._limits.max_tick_gap_s:
            return self._fault("tick_timeout")
        if sample.sequence != self._last_sequence + 1:
            return self._fault("sequence_discontinuity")
        if not _finite(requested_action) or abs(requested_action) > 1:
            return self._fault("invalid_normalized_action")

        amplitude = self._limits.abs_action_max
        target = max(-amplitude, min(amplitude, float(requested_action)))
        delta = self._limits.slew_per_s * elapsed
        action = max(self._last_action - delta, min(self._last_action + delta, target))
        action = max(-amplitude, min(amplitude, action))
        self._store_snapshot(now_s, sample)
        self._last_action = action
        self._reason = "permitted"
        return Decision(self._state, True, action, self._reason)
