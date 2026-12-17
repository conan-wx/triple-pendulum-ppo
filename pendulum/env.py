"""Near-upright balancing for a cart with three serial passive links."""

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


_XML = Path(__file__).resolve().parent / "assets" / "triple_pendulum.xml"


class TriplePendulumEnv(gym.Env):
    """Move the cart to balance all three passive links.

    The eight observations are [x, q1, q2, q3, xdot, q1dot, q2dot, q3dot]
    in SI units. All hinge coordinates are relative; positive angle rotates
    the link toward +x, and zero on all three hinges has every link upright.
    The single action is a normalized horizontal force, where +1 is +20 N.
    This is a balance-only task, not swing-up.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 100}

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 5,
        reset_scale: float = 1.0,
        max_steps: int = 500,
    ):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.frame_skip = self._positive_int(frame_skip, "frame_skip")
        self.max_steps = self._positive_int(max_steps, "max_steps")
        self.reset_scale = self._scale(reset_scale)
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(_XML))
        self.data = mujoco.MjData(self.model)
        self.cart_limit = 0.80
        self.angle_limit = np.deg2rad(35.0)
        self.max_force = float(self.model.actuator_gear[0, 0])
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.metadata = {**type(self).metadata, "render_fps": max(1, round(1.0 / self.dt))}
        self._renderer: mujoco.Renderer | None = None
        self._elapsed_steps = 0
        self._needs_reset = True

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _scale(value: float) -> float:
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("reset_scale must be finite and nonnegative")
        return value

    @property
    def dt(self) -> float:
        """Time per policy step in seconds."""
        return float(self.model.opt.timestep * self.frame_skip)

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Set finite raw position/velocity vectors and update derived state."""
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        if qpos.shape != (4,) or qvel.shape != (4,):
            raise ValueError("qpos and qvel must each have shape (4,)")
        if not np.all(np.isfinite(qpos)) or not np.all(np.isfinite(qvel)):
            raise ValueError("qpos and qvel must contain only finite values")
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.qacc_warmstart[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def _observation(self) -> np.ndarray:
        return np.concatenate((self.data.qpos, self.data.qvel), dtype=np.float32)

    def _info(self, action: float, failure_reason: str | None) -> dict[str, Any]:
        abs_angles = np.cumsum(self.data.qpos[1:])
        abs_angular_velocities = np.cumsum(self.data.qvel[1:])
        return {
            "abs_angles": abs_angles,
            "abs_angular_velocities": abs_angular_velocities,
            "cart_position": float(self.data.qpos[0]),
            "cart_velocity": float(self.data.qvel[0]),
            "normalized_action": float(action),
            "force": float(action * self.max_force),
            "elapsed_steps": self._elapsed_steps,
            "sim_time": float(self.data.time),
            "failure_reason": failure_reason,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Seeded near-upright reset or explicit raw qpos/qvel overrides."""
        super().reset(seed=seed)
        options = {} if options is None else options
        scale = self._scale(options.get("reset_scale", self.reset_scale))
        mujoco.mj_resetData(self.model, self.data)
        # Sample independent ABSOLUTE link angles/rates, then convert them
        # into the RELATIVE coordinates required by the serial MJCF chain.
        qpos = scale * self.np_random.uniform(-1.0, 1.0, size=4)
        qvel = scale * self.np_random.uniform(-1.0, 1.0, size=4)
        qpos[0] *= 0.025
        qvel[0] *= 0.030
        qpos[1:] = np.diff(qpos[1:] * 0.015, prepend=0.0)
        qvel[1:] = np.diff(qvel[1:] * 0.060, prepend=0.0)
        self.set_state(options.get("qpos", qpos), options.get("qvel", qvel))
        self._elapsed_steps = 0
        self._needs_reset = False
        return self._observation(), self._info(0.0, None)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before step() or after an episode ends.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (1,):
            raise ValueError("action must have shape (1,)")
        if not np.isfinite(action[0]):
            raise ValueError("action must be finite")
        control = float(np.clip(action[0], -1.0, 1.0))
        self.data.ctrl[0] = control
        time_before = float(self.data.time)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._elapsed_steps += 1
        obs = self._observation()
        info = self._info(control, None)
        failure = None

        # MuJoCo may reset invalid states internally. Catch that alongside
        # explicit nonfinite observations, rather than crediting a reset.
        if not np.all(np.isfinite(obs)) or not np.isclose(
            float(self.data.time), time_before + self.dt, rtol=0.0, atol=1e-9
        ):
            failure = "nonfinite"
        elif abs(info["cart_position"]) > self.cart_limit:
            failure = "track_limit"
        elif np.max(np.abs(info["abs_angles"])) > self.angle_limit:
            failure = "angle_limit"

        terminated = failure is not None
        truncated = not terminated and self._elapsed_steps >= self.max_steps
        info["failure_reason"] = failure
        self._needs_reset = terminated or truncated
        if terminated:
            # A finite terminal observation keeps monitoring and logs usable.
            return (
                np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0),
                -1.0,
                terminated,
                truncated,
                info,
            )

        angular_cost = float(np.mean(np.square(info["abs_angles"] / self.angle_limit)))
        rate_cost = float(np.mean(np.square(info["abs_angular_velocities"] / 8.0)))
        cart_cost = (info["cart_position"] / self.cart_limit) ** 2
        velocity_cost = (info["cart_velocity"] / 3.0) ** 2
        reward = 1.0 - 0.55 * angular_cost - 0.20 * cart_cost - 0.02 * control**2
        reward -= 0.04 * rate_cost + 0.02 * velocity_cost
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=540, width=960)
        # mj_step can leave derived poses describing the start of its final
        # substep. Update them without changing the time or integrated state.
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera="front")
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
