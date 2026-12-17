"""Time-varying LQR swing-up tracking and terminal hold (simulation)."""

from pathlib import Path

import numpy as np

from .control import LQRController
from .env import TriplePendulumEnv
from .swingup_plan import DOWN, Dynamics, SCALE, _digest


def _periodic_error(state, ref):
    err = np.asarray(state, dtype=float) - ref
    err[1:4] = (err[1:4] + np.pi) % (2 * np.pi) - np.pi
    return err


def _absolute(values):
    return np.cumsum(values)


class SwingUpController:
    """Track a fixed nominal swing-up plan without reading the simulator state.

    Only raw sensor-style observations are used for feedback. LQR hold begins
    once the fixed plan has finished and the system is in the capture region.
    An optional terminal_policy may replace LQR after the same capture check;
    it must accept one raw state and return one normalized action.
    """

    def __init__(self, states, controls, gains, terminal_policy):
        self.states = states
        self.controls = controls
        self.gains = gains
        self.terminal_policy = terminal_policy
        self.reset()

    @classmethod
    def from_env(cls, env, checkpoint, terminal_policy=None):
        with np.load(checkpoint, allow_pickle=False) as plan:
            states = np.array(plan["states"], dtype=float)
            controls = np.array(plan["controls"], dtype=float)
            block = int(plan["block"])
            knot_dt = float(plan["dt"])
            defect = float(plan["defect"])
            expected_hash = str(plan["mjcf_sha256"])
        asset = Path(__file__).resolve().parent/"assets"/"triple_pendulum.xml"
        if _digest(asset) != expected_hash:
            raise ValueError("trajectory XML fingerprint does not match this project")
        if not np.isfinite(defect) or defect > 2e-5:
            raise ValueError("trajectory checkpoint has not converged; resume planning")
        if (controls.ndim != 1 or len(controls) == 0 or
            states.shape != (len(controls) + 1, 8) or block < 1 or
            not np.all(np.isfinite(states)) or not np.all(np.isfinite(controls)) or
            not np.allclose(states[0], DOWN, atol=1e-10) or
            not np.allclose(states[-1], 0, atol=1e-10) or
            np.max(np.abs(controls)) > 1):
            raise ValueError("invalid state or force in swing-up checkpoint")

        expected_dt = float(env.unwrapped.dt)
        if not np.isclose(expected_dt * block, knot_dt, rtol=0, atol=1e-10):
            raise ValueError("trajectory action interval does not match environment")
        # Synthesis always uses nominal model data, even if eval env has
        # unknown force/damping perturbations. It never reads eval env state.
        with_nominal = TriplePendulumEnv(frame_skip=env.unwrapped.frame_skip)
        try:
            dyn = Dynamics(with_nominal, block=1)
            refs = []
            u10 = np.repeat(controls, block)
            for knot, u in enumerate(controls):
                x = states[knot]
                for _ in range(block):
                    refs.append(x)
                    x = dyn(x, u)
                gap = np.max(np.abs((x-states[knot+1])/SCALE))
                if gap > 2e-5:
                    raise ValueError("nominal rollout does not match checkpoint states")
            refs = np.asarray(refs)
            if np.max(np.abs(refs[:,0])) >= 0.79:
                raise ValueError("nominal trajectory exceeds allowed rail travel")
            K = cls._synthesize(dyn, refs, u10)
            hold = LQRController.from_env(with_nominal) if terminal_policy is None else terminal_policy
        finally:
            with_nominal.close()
        return cls(refs, u10, K, hold)

    @staticmethod
    def _synthesize(dyn, refs, controls):
        # All feedback gains use physical cart position and absolute world
        # orientations, mapped from the relative raw observation coordinates.
        tr = np.eye(8)
        tr[1:4,1:4] = np.tril(np.ones((3,3)))
        tr[5:8,5:8] = np.tril(np.ones((3,3)))
        Q = tr.T @ np.diag([50.,95.,65.,45.,1.5,2.,1.,.5]) @ tr
        R = np.array([[0.25]])
        eps = 1e-5
        d = np.eye(8)*eps
        P = 100 * Q
        gains = np.empty((len(controls),1,8))
        for k in range(len(controls)-1, -1, -1):
            x,u = refs[k],controls[k]
            A = np.column_stack([(dyn(x+e,u)-dyn(x-e,u))/(2*eps) for e in d])
            B = ((dyn(x,u+eps)-dyn(x,u-eps))/(2*eps)).reshape(8,1)
            K = np.linalg.solve(R + B.T@P@B, B.T@P@A)
            Ap = A-B@K
            P = Q + K.T@R@K + Ap.T@P@Ap
            P = (P+P.T)/2
            gains[k] = K
        return gains

    def reset(self):
        self.step_count = 0
        self.phase = "swing_up"
        self.capture_step = None

    def __call__(self, observation):
        y = np.asarray(observation, dtype=float)
        if y.shape != (8,) or not np.all(np.isfinite(y)):
            raise ValueError("swing-up tracker requires a finite eight-dimensional observation")
        k = self.step_count
        self.step_count += 1
        if k < len(self.controls):
            e = _periodic_error(y,self.states[k])
            u = self.controls[k] - float((self.gains[k]@e)[0])
            return np.array([np.clip(u,-1,1)],dtype=np.float32)
        upright = _periodic_error(y, np.zeros(8))
        if self.phase == "swing_up":
            abs_angles = (np.cumsum(upright[1:4])+np.pi) % (2*np.pi)-np.pi
            if (abs(y[0]) <= 0.25 and abs(y[4]) <= 0.5
                and np.max(np.abs(abs_angles)) <= np.deg2rad(5)
                and np.max(np.abs(_absolute(y[5:8]))) <= 0.75):
                self.phase = "stabilize"
                self.capture_step = k
            else:
                self.phase = "capture_failed"
        if self.phase == "capture_failed":
            return np.zeros(1,dtype=np.float32)
        return np.clip(np.asarray(self.terminal_policy(upright),dtype=float).reshape(1), -1, 1).astype(np.float32)
