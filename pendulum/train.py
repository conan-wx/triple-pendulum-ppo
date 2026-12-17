"""Train a PPO policy for the near-upright triple-pendulum simulation."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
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
    parser.add_argument("--resume", type=Path,
                        help="trusted prior .zip or checkpoint directory/latest.json")
    parser.add_argument("--allow-env-change", action="store_true",
                        help="on resume allow changing --reset-scale and --max-steps")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="save at a completed update after this many transitions; 0 disables")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    rollout = args.n_envs * args.n_steps
    if args.batch_size < 2 or rollout < args.batch_size or rollout % args.batch_size:
        parser.error("--batch-size must be at least 2 and divide n-envs × n-steps")
    if args.residual_gain > 1:
        parser.error("--residual-gain must be in [0, 1]")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every cannot be negative")
    if args.allow_env_change and args.resume is None:
        parser.error("--allow-env-change applies only to resumed training")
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


def _json_atomic(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _save_atomic(model, path, metadata):
    # Commit the new ZIP and its sidecar before publishing a resume pointer.
    tmp_zip = path.with_name(path.stem + ".tmp.zip")
    model.save(tmp_zip)
    tmp_zip.replace(path)
    _json_atomic(path.with_suffix(".train.json"), metadata)


def _resume_path(value):
    if value.is_dir():
        value = value / "latest.json"
    if value.name == "latest.json":
        pointer = json.loads(value.read_text(encoding="utf-8"))
        target = pointer["checkpoint"]
        if Path(target).name != target:
            raise ValueError("checkpoint pointer must refer to a filename in its own directory")
        value = value.with_name(target)
    if value.suffix != ".zip" or not value.is_file():
        raise ValueError("resume requires a trusted existing PPO .zip")
    return value


class _PeriodicSave(BaseCallback):
    """Save from _on_rollout_start, after the preceding rollout was trained."""

    def __init__(self, path, requested_period, start_steps, make_metadata):
        super().__init__()
        self.path = path
        self.period = requested_period
        self.last_steps = start_steps
        self.make_metadata = make_metadata

    def _on_rollout_start(self):
        self._maybe_save()

    def _on_training_end(self):
        self._maybe_save()

    def _on_step(self):
        return True

    def _maybe_save(self):
        steps = int(self.model.num_timesteps)
        if steps - self.last_steps < self.period:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / f"step-{steps:012d}.zip"
        _save_atomic(self.model, target, self.make_metadata(steps))
        _json_atomic(self.path / "latest.json", {
            "checkpoint": target.name,
            "actual_timesteps": steps,
        })
        self.last_steps = steps
        print(f"Saved completed PPO update at {steps}: {target}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    gain = args.residual_gain if args.mode == "residual" else None

    def make_env():
        env = TriplePendulumEnv(reset_scale=args.reset_scale, max_steps=args.max_steps)
        if args.mode == "residual":
            env = ResidualLQREnv(env, args.residual_gain)
        return Monitor(env)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    vec_env = DummyVecEnv([make_env for _ in range(args.n_envs)])
    checkpoint_dir = args.output.with_suffix(".checkpoints")
    try:
        environment = {
            "reset_scale": args.reset_scale,
            "max_steps": args.max_steps,
            "control_dt_s": vec_env.envs[0].unwrapped.dt,
            "observation": "raw relative joint angles and velocities, no VecNormalize",
        }
        training = {
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "n_epochs": args.n_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "torch_threads": args.torch_threads,
        }
        resumed_path = None
        starting_steps = 0
        if args.resume is not None:
            resumed_path = _resume_path(args.resume)
            prior = json.loads(resumed_path.with_suffix(".train.json").read_text(encoding="utf-8"))
            if (prior["policy_mode"], prior["residual_gain"], prior["seed"]) != (args.mode, gain, args.seed):
                raise ValueError("resume requires the same --mode, --seed and residual gain")
            unchecked = {"torch_threads"}
            if any(prior["training"].get(k) != v for k, v in training.items() if k not in unchecked):
                raise ValueError("resume requires matching PPO rollout and optimizer CLI settings")
            if args.allow_env_change:
                env_compare = ("control_dt_s", "observation")
            else:
                env_compare = tuple(environment)
            if any(prior["environment"].get(k) != environment[k] for k in env_compare):
                raise ValueError("resume environment differs; --allow-env-change can change reset scale and episode length")
            ppo = PPO.load(resumed_path, env=vec_env, device="cpu", force_reset=True)
            starting_steps = int(ppo.num_timesteps)
            if starting_steps != prior["actual_timesteps"]:
                raise ValueError("checkpoint and training sidecar timestep counts do not match")
            print(f"Resuming PPO from {starting_steps} timesteps: {resumed_path}", flush=True)
        else:
            ppo = PPO(
                "MlpPolicy", vec_env, learning_rate=args.learning_rate,
                n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.n_epochs, seed=args.seed, device="cpu",
                verbose=int(args.verbose),
            )
        ppo.verbose = int(args.verbose)
        versions = {
            name: version(name)
            for name in ("mujoco", "gymnasium", "numpy", "scipy",
                         "stable-baselines3", "torch")
        }

        def metadata(steps):
            return {
                "policy_mode": args.mode,
                "residual_gain": gain,
                "task": "near-upright stabilization (no swing-up)",
                "seed": args.seed,
                "requested_timesteps": starting_steps + args.timesteps,
                "requested_additional_timesteps": args.timesteps,
                "actual_timesteps": steps,
                "resumed_from": str(resumed_path) if resumed_path else None,
                "resume_behavior": "new simulator rollout; continuation is not bitwise",
                "environment": environment,
                "training": training,
                "versions": versions,
            }

        callback = (_PeriodicSave(checkpoint_dir, args.checkpoint_every, starting_steps, metadata)
                    if args.checkpoint_every else None)
        ppo.learn(total_timesteps=args.timesteps, reset_num_timesteps=resumed_path is None,
                  callback=callback)
        steps = int(ppo.num_timesteps)
        _save_atomic(ppo, args.output, metadata(steps))
    finally:
        vec_env.close()
    print(f"Saved {args.mode} PPO after {steps} timesteps:")
    print(f"  checkpoint: {args.output}")
    print(f"  settings:   {args.output.with_suffix('.train.json')}")


if __name__ == "__main__":
    main()
