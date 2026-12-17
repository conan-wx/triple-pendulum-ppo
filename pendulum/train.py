"""Train a PPO policy for the near-upright triple-pendulum simulation."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from .control import LQRController, residual_action
from .env import TriplePendulumEnv


class ResidualLQREnv(gym.Wrapper):
    """PPO observes raw state and supplies a bounded correction to LQR."""

    def __init__(self, env, gain):
        super().__init__(env)
        self.baseline = LQRController.from_env(env)
        self.gain = gain
        self.last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        if self.last_obs is None:
            raise RuntimeError("reset must be called before step")
        base = self.baseline(self.last_obs)
        ctrl = residual_action(base, action, self.gain)
        obs, reward, terminated, truncated, info = self.env.step(ctrl)
        self.last_obs = None if terminated or truncated else obs
        return obs, reward, terminated, truncated, {
            **info,
            "lqr_action": float(base[0]),
            "applied_action": float(ctrl[0]),
        }


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _nonnegative_float(value):
    result = float(value)
    if not np.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=_positive_int, default=100_000,
                        help="minimum PPO timesteps (rollout-sized rounding applies)")
    parser.add_argument("--n-envs", type=_positive_int, default=4)
    parser.add_argument("--n-steps", type=_positive_int, default=256,
                        help="rollout length per environment per update")
    parser.add_argument("--n-epochs", type=_positive_int, default=10)
    parser.add_argument("--batch-size", type=_positive_int, default=64)
    parser.add_argument("--learning-rate", type=_nonnegative_float, default=3e-4)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max-steps", type=_positive_int, default=500)
    parser.add_argument("--reset-scale", type=_nonnegative_float, default=1.0)
    parser.add_argument("--mode", choices=("direct", "residual"), default="direct")
    parser.add_argument("--residual-gain", type=_nonnegative_float, default=0.25)
    parser.add_argument("--torch-threads", type=_positive_int, default=1)
    parser.add_argument("--output", type=Path, default=Path("runs/ppo.zip"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    rollout = args.n_envs * args.n_steps
    if args.batch_size < 2 or rollout < args.batch_size or rollout % args.batch_size:
        parser.error("--batch-size must be at least 2 and divide n-envs × n-steps")
    if args.residual_gain > 1:
        parser.error("--residual-gain must be in [0, 1]")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0 <= args.seed < 2**32 - args.n_envs:
        parser.error("--seed must be nonnegative and leave room for per-env offsets")
    if args.output.suffix == "":
        args.output = args.output.with_suffix(".zip")
    if args.output.suffix != ".zip":
        parser.error("--output must have a .zip extension (or no extension)")
    sidecar = args.output.with_suffix(".train.json")
    if not args.overwrite and (args.output.exists() or sidecar.exists()):
        parser.error("output already exists; choose another path or use --overwrite")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)

    def make_env():
        env = TriplePendulumEnv(reset_scale=args.reset_scale, max_steps=args.max_steps)
        if args.mode == "residual":
            env = ResidualLQREnv(env, args.residual_gain)
        return Monitor(env)

    vec_env = DummyVecEnv([make_env for _ in range(args.n_envs)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = args.output.with_suffix(".train.json")
    try:
        ppo = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            seed=args.seed,
            device="cpu",
            verbose=int(args.verbose),
        )
        ppo.learn(total_timesteps=args.timesteps)
        ppo.save(args.output)
        metadata = {
            "policy_mode": args.mode,
            "residual_gain": args.residual_gain if args.mode == "residual" else None,
            "task": "near-upright stabilization (no swing-up)",
            "seed": args.seed,
            "requested_timesteps": args.timesteps,
            "actual_timesteps": ppo.num_timesteps,
            "environment": {
                "reset_scale": args.reset_scale,
                "max_steps": args.max_steps,
                "control_dt_s": vec_env.envs[0].unwrapped.dt,
                "observation": "raw relative joint angles and velocities, no VecNormalize",
            },
            "training": {
                "n_envs": args.n_envs,
                "n_steps": args.n_steps,
                "n_epochs": args.n_epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "torch_threads": args.torch_threads,
            },
            "versions": {
                name: version(name)
                for name in ("mujoco", "gymnasium", "numpy", "scipy",
                             "stable-baselines3", "torch")
            },
        }
        sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        vec_env.close()
    print(f"Saved {args.mode} PPO after {metadata['actual_timesteps']} timesteps:")
    print(f"  checkpoint: {args.output}")
    print(f"  settings:   {sidecar}")


if __name__ == "__main__":
    main()
