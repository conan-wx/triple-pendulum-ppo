"""Downward-rest swing-up with independently measured upright hold time."""

from collections import deque
from math import floor
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from .平衡环境 import TriplePendulumEnv


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Map radians to [-pi, pi), matching the physical orientation."""
    return (np.asarray(angles) + np.pi) % (2.0 * np.pi) - np.pi


class TriplePendulumSwingupEnv(TriplePendulumEnv):
    """Same plant as the balance benchmark, but starts hanging motionless.

    The default reset is exactly [x, q1, q2, q3] = [0, pi, 0, 0] with zero
    velocity. Positive reset_scale gives independent bounded perturbations to
    cart position (±5 mm × scale) and the ABSOLUTE orientation of each link
    (±0.005 rad × scale), still with zero velocities. Explicit raw qpos/qvel
    reset options are diagnostic overrides, not valid downward-rest trials.

    Only a rail boundary crossing or invalid simulation state terminates the
    episode; time limits cause truncation. Reaching upright is tracked, not
    terminal. The hold timer uses true wrapped angles at each integrator
    sample; a candidate must be upright at both ends of each credited interval.
    This is a numerical simulation criterion, not a continuous-time proof.
    Applied force can be delayed; observations can be noisy. Neither affects
    how the true underlying state is judged. Friction modifiers act on the
    physics model: viscous damping scales and optional Coulomb friction loss.
    """

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 5,
        reset_scale: float = 0.0,
        max_steps: int = 12_000,
        hold_seconds: float = 60.0,
        angle_threshold_deg: float = 5.0,
        cart_friction_scale: float = 1.0,
        hinge_friction_scale: float = 1.0,
        action_delay_steps: int = 0,
        observation_noise_std: float | np.ndarray = 0.0,
        cart_coulomb_friction: float = 0.0,
        hinge_coulomb_friction: float = 0.0,
    ):
        super().__init__(render_mode, frame_skip, reset_scale, max_steps)
        self.hold_seconds = float(hold_seconds)
        if not np.isfinite(self.hold_seconds) or self.hold_seconds <= 0.0:
            raise ValueError("hold_seconds must be finite and positive")
        self.angle_threshold_deg = float(angle_threshold_deg)
        if not 0.0 < self.angle_threshold_deg < 180.0:
            raise ValueError("angle_threshold_deg must be in (0, 180)")
        self.angle_limit = float(np.deg2rad(self.angle_threshold_deg))
        self._timestep = float(self.model.opt.timestep)
        # Quantize in integration intervals, not rounded wall-clock time.
        # nextafter guards values such as 0.06/0.002 one ULP below an integer.
        self.required_hold_substeps = floor(
            float(np.nextafter(self.hold_seconds / self._timestep, np.inf))
        ) + 1

        self.cart_friction_scale = self._nonnegative(cart_friction_scale, "cart_friction_scale")
        self.hinge_friction_scale = self._nonnegative(hinge_friction_scale, "hinge_friction_scale")
        self.cart_coulomb_friction = self._nonnegative(cart_coulomb_friction, "cart_coulomb_friction")
        self.hinge_coulomb_friction = self._nonnegative(hinge_coulomb_friction, "hinge_coulomb_friction")
        self.model.dof_damping[0] *= self.cart_friction_scale
        self.model.dof_damping[1:] *= self.hinge_friction_scale
        self.model.dof_frictionloss[0] += self.cart_coulomb_friction
        self.model.dof_frictionloss[1:] += self.hinge_coulomb_friction

        if (
            not isinstance(action_delay_steps, (int, np.integer))
            or isinstance(action_delay_steps, bool)
            or action_delay_steps < 0
        ):
            raise ValueError("action_delay_steps must be a nonnegative integer")
        self.action_delay_steps = int(action_delay_steps)
        noise = np.asarray(observation_noise_std, dtype=np.float64)
        if noise.ndim == 0:
            noise = np.full(8, noise.item(), dtype=np.float64)
        if noise.shape != (8,) or not np.all(np.isfinite(noise)) or np.any(noise < 0):
            raise ValueError("observation_noise_std must be finite, nonnegative and scalar or (8,)")
        self.observation_noise_std = noise.copy()
        self._has_noise = bool(np.any(noise))
        self._delay_line: deque[float] = deque()
        self._trial_start_mode = ""
        self._current_hold_substeps = 0
        self._longest_hold_substeps = 0

    @staticmethod
    def _nonnegative(value: float, name: str) -> float:
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
        return value

    def _physical_obs(self) -> np.ndarray:
        return np.concatenate((self.data.qpos, self.data.qvel))

    def _measurement(self, physical: np.ndarray) -> np.ndarray:
        if self._has_noise:
            physical = physical + self.np_random.normal(0.0, self.observation_noise_std)
        obs = physical.astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def _swing_info(
        self, commanded: float, applied: float, failure: str | None
    ) -> dict[str, Any]:
        info = super()._info(applied, failure)
        unwrapped = info["abs_angles"]
        wrapped = wrap_to_pi(unwrapped)
        info.update(
            {
                "abs_angles": wrapped,
                "wrapped_abs_angles": wrapped.copy(),
                "unwrapped_abs_angles": unwrapped,
                "true_observation": self._physical_obs(),
                "commanded_action": commanded,
                "applied_action": applied,
                "upright_seconds": self._current_hold_substeps * self._timestep,
                "longest_upright_seconds": self._longest_hold_substeps * self._timestep,
                "upright_substeps": self._current_hold_substeps,
                "longest_upright_substeps": self._longest_hold_substeps,
                "required_hold_substeps": self.required_hold_substeps,
                "in_upright_band": bool(
                    failure is None
                    and abs(info["cart_position"]) <= self.cart_limit
                    and np.all(np.abs(wrapped) <= self.angle_limit)
                ),
                "success": bool(
                    failure is None and self._longest_hold_substeps >= self.required_hold_substeps
                ),
                "start_mode": self._trial_start_mode,
                "perturbations": {
                    "cart_friction_scale": self.cart_friction_scale,
                    "hinge_friction_scale": self.hinge_friction_scale,
                    "cart_coulomb_friction": self.cart_coulomb_friction,
                    "hinge_coulomb_friction": self.hinge_coulomb_friction,
                    "action_delay_steps": self.action_delay_steps,
                    "observation_noise_std": self.observation_noise_std.copy(),
                },
            }
        )
        return info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # Intentionally use Gymnasium's seed setup, not the inherited
        # balance environment's different reset distribution.
        gym.Env.reset(self, seed=seed)
        options = {} if options is None else options
        scale = self._scale(options.get("reset_scale", self.reset_scale))
        mujoco.mj_resetData(self.model, self.data)
        offsets = self.np_random.uniform(-0.005, 0.005, size=4) * scale
        qpos = np.r_[offsets[0], np.diff(np.pi + offsets[1:], prepend=0.0)]
        self.set_state(options.get("qpos", qpos), options.get("qvel", np.zeros(4)))
        if "qpos" in options or "qvel" in options:
            self._trial_start_mode = "explicit_state"
        else:
            self._trial_start_mode = "downward_exact" if scale == 0.0 else "downward_seeded_rest"
        self._delay_line = deque([0.0] * self.action_delay_steps)
        self._elapsed_steps = 0
        self._needs_reset = False
        self._current_hold_substeps = 0
        self._longest_hold_substeps = 0
        info = self._swing_info(0.0, 0.0, None)
        return self._measurement(info["true_observation"]), info

    def _failure(self) -> str | None:
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
            return "nonfinite"
        if abs(self.data.qpos[0]) > self.cart_limit:
            return "track_limit"
        return None

    def _in_band(self) -> bool:
        return bool(np.all(np.abs(wrap_to_pi(np.cumsum(self.data.qpos[1:]))) <= self.angle_limit))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before step() or after an episode ends.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (1,) or not np.isfinite(action[0]):
            raise ValueError("action must have shape (1,) and be finite")
        commanded = float(np.clip(action[0], -1.0, 1.0))
        self._delay_line.append(commanded)
        applied = self._delay_line.popleft()
        self.data.ctrl[0] = applied
        failure = self._failure()
        if failure is None:
            previous_inside = self._in_band()
            for _ in range(self.frame_skip):
                time_before = float(self.data.time)
                mujoco.mj_step(self.model, self.data)
                failure = self._failure()
                # Time discontinuity detects MuJoCo auto-reset on invalid state.
                if abs(float(self.data.time) - time_before - self._timestep) > 1e-9:
                    failure = "nonfinite"
                if failure is not None:
                    self._current_hold_substeps = 0
                    break
                inside = self._in_band()
                if inside and previous_inside:
                    self._current_hold_substeps += 1
                    self._longest_hold_substeps = max(
                        self._longest_hold_substeps, self._current_hold_substeps
                    )
                else:
                    self._current_hold_substeps = 0
                previous_inside = inside

        self._elapsed_steps += 1
        terminated = failure is not None
        truncated = not terminated and self._elapsed_steps >= self.max_steps
        self._needs_reset = terminated or truncated
        info = self._swing_info(commanded, applied, failure)
        obs = self._measurement(info["true_observation"])
        if terminated:
            reward = -5.0
        else:
            # Genuine physical upright height, not raw angle sign/turn count.
            height = float(np.mean((1.0 + np.cos(info["abs_angles"])) / 2.0))
            cart_cost = (info["cart_position"] / self.cart_limit) ** 2
            reward = height - 0.20 * cart_cost - 0.01 * applied**2
            reward += 0.50 if info["in_upright_band"] else 0.0
        return obs, float(reward), terminated, truncated, info
