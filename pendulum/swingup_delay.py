"""Predictive compensation for a calibrated fixed integer actuation delay."""

from __future__ import annotations

from collections import deque
from typing import Callable

import mujoco
import numpy as np

from .env import TriplePendulumEnv
from .swingup_control import SwingUpController


def _nominal_prediction(frame_skip: int) -> Callable[[np.ndarray, float], np.ndarray]:
    """Build a one-decision propagator, separate from the simulator under test."""
    nominal = TriplePendulumEnv(frame_skip=frame_skip)
    model = nominal.model
    data = mujoco.MjData(model)
    nominal.close()

    def predict(state: np.ndarray, command: float) -> np.ndarray:
        data.qpos[:] = state[:4]
        data.qvel[:] = state[4:]
        data.ctrl[0] = command
        data.time = 0.0
        mujoco.mj_step(model, data, nstep=frame_skip)
        return np.concatenate((data.qpos, data.qvel))

    return predict


class DelayCompensatedSwingUp:
    """Track after compensating known fixed motor latency with nominal physics.

    Commands issued but not yet applied are propagated through a private
    nominal model, starting from the latest sensor observation. The tracker
    then uses the reference at the time when the new command will take effect.
    This uses a user-supplied calibrated delay, not private simulator state
    and not an online delay estimate. Sensor delays, jitter and unknown
    integer/non-integer delays are outside this controller's guarantee.
    """

    def __init__(
        self,
        tracker: SwingUpController,
        predict: Callable[[np.ndarray, float], np.ndarray] | None,
        calibrated_delay_steps: int,
    ):
        if (
            not isinstance(calibrated_delay_steps, (int, np.integer))
            or isinstance(calibrated_delay_steps, bool)
            or calibrated_delay_steps < 0
        ):
            raise ValueError("calibrated_delay_steps must be a nonnegative integer")
        self.calibrated_delay_steps = int(calibrated_delay_steps)
        if self.calibrated_delay_steps and not callable(predict):
            raise ValueError("positive calibrated delay needs a one-step prediction model")
        self.tracker = tracker
        self._predict = predict
        self._pending: deque[float] = deque()
        self.reset()

    @classmethod
    def from_env(
        cls,
        env,
        checkpoint,
        *,
        calibrated_delay_steps: int,
        terminal_policy=None,
    ) -> DelayCompensatedSwingUp:
        tracker = SwingUpController.from_env(env, checkpoint, terminal_policy)
        predict = (
            _nominal_prediction(env.unwrapped.frame_skip) if calibrated_delay_steps else None
        )
        return cls(tracker, predict, calibrated_delay_steps)

    @property
    def phase(self):
        return self.tracker.phase

    @property
    def capture_step(self):
        return self.tracker.capture_step

    def reset(self) -> None:
        self.tracker.reset()
        delay = self.calibrated_delay_steps
        self._pending = deque([0.0] * delay)
        if delay:
            self.tracker.step_count = delay

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        if not self.calibrated_delay_steps:
            # Preserve the exact raw path, including input precision and
            # output dtype, when no compensation is necessary.
            return self.tracker(observation)

        predicted = np.asarray(observation, dtype=np.float64)
        if predicted.shape != (8,) or not np.all(np.isfinite(predicted)):
            raise ValueError("delay compensation requires a finite eight-element observation")
        for pending in self._pending:
            predicted = self._predict(predicted, pending)
        action = self.tracker(predicted)
        self._pending.append(float(action[0]))
        self._pending.popleft()
        return action
