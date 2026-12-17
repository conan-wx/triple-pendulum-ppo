"""Nominal discrete LQR for the MuJoCo near-upright task."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are


def linearize(env, epsilon=1e-5):
    """Return finite-difference (A, B) for one environment control interval.

    Uses an independent MjData, so constructing a controller never alters the
    episode. State order is [x, q1..q3, dx, dq1..dq3]; input is the normalized
    motor control in the MJCF, not a force in newtons.
    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    target = env.unwrapped
    model = target.model
    if (model.nq, model.nv, model.nu) != (4, 4, 1):
        raise ValueError("expected four positions, four velocities, and one actuator")
    data = mujoco.MjData(model)

    def propagate(state, action):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = state[:4]
        data.qvel[:] = state[4:]
        data.ctrl[:] = action
        mujoco.mj_forward(model, data)
        for _ in range(target.frame_skip):
            mujoco.mj_step(model, data)
        return np.concatenate((data.qpos, data.qvel))

    origin = np.zeros(8)
    if np.max(np.abs(propagate(origin, 0.0))) > 1e-7:
        raise ValueError("the model's all-zero upright state is not a fixed point")
    perturbations = np.eye(8) * epsilon
    A = np.column_stack(
        [(propagate(d, 0.0) - propagate(-d, 0.0)) / (2.0 * epsilon)
         for d in perturbations]
    )
    B = ((propagate(origin, epsilon) - propagate(origin, -epsilon))
         / (2.0 * epsilon)).reshape(-1, 1)
    return A, B


def residual_action(baseline_action, policy_action, gain=0.25):
    """Compose normalized actions for the explicitly labelled LQR+PPO policy."""
    if not np.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError("residual gain must be in [0, 1]")
    base = np.asarray(baseline_action, dtype=float).reshape(1)
    policy = np.asarray(policy_action, dtype=float).reshape(1)
    return np.clip(base + gain * np.clip(policy, -1, 1), -1, 1).astype(np.float32)


@dataclass(frozen=True)
class LQRController:
    """Bounded state feedback around the all-upright, cart-centered equilibrium."""

    gain: np.ndarray
    spectral_radius: float

    @classmethod
    def from_env(cls, env):
        A, B = linearize(env)
        # Each angle is weighted relative to the world vertical; the measured
        # joint coordinates in obs are relative to the preceding link.
        absolute = np.eye(8)
        absolute[1:4, 1:4] = np.tril(np.ones((3, 3)))
        absolute[5:8, 5:8] = np.tril(np.ones((3, 3)))
        costs = np.diag([50.0, 95.0, 65.0, 45.0, 1.5, 2.0, 1.0, 0.5])
        Q = absolute.T @ costs @ absolute
        R = np.array([[0.25]])
        P = solve_discrete_are(A, B, Q, R)
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        radius = float(np.max(np.abs(np.linalg.eigvals(A - B @ K))))
        if not np.isfinite(radius) or radius >= 1:
            raise ValueError("the synthesized unsaturated linear feedback is unstable")
        return cls(gain=K, spectral_radius=radius)

    def __call__(self, observation):
        state = np.asarray(observation, dtype=float)
        if state.shape != (8,) or not np.all(np.isfinite(state)):
            raise ValueError("LQR expects one finite eight-element raw observation")
        return np.clip(-self.gain @ state, -1, 1).astype(np.float32)
