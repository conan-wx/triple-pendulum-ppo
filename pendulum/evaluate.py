"""Replay reproducible balance-only tests and export measurements in SI units."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .env import TriplePendulumEnv

Policy = Callable[[np.ndarray], np.ndarray]
ANGLE_KEYS = [f"rod{i}_abs_angle_deg" for i in range(1, 4)]
RATE_KEYS = [f"rod{i}_abs_rate_rad_s" for i in range(1, 4)]
TRAJECTORY_FIELDS = [
    "episode", "seed", "step", "sim_time_s", "cart_position_m", "cart_velocity_m_s",
    *ANGLE_KEYS, *RATE_KEYS, "action_normalized", "force_n", "reward",
    "in_balance_band", "terminated", "truncated", "failure_reason",
]


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson binomial confidence interval."""
    if not 0 <= successes <= trials or trials == 0:
        raise ValueError("Require 0 <= successes <= trials and trials > 0.")
    z = 1.959963984540054
    proportion = successes / trials
    scale = 1.0 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / scale
    radius = z * math.sqrt((proportion * (1.0 - proportion) + z * z / (4 * trials)) / trials) / scale
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == trials else min(1.0, center + radius)
    return lower, upper


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _stat(values: list[float], reducer: Callable[[np.ndarray], float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(reducer(arr)) if len(arr) else None


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _in_balance_band(angle_degrees: np.ndarray, tolerance: float) -> bool:
    return bool(np.all(np.isfinite(angle_degrees)) and np.all(np.abs(angle_degrees) <= tolerance))


def _sample(
    episode: int, seed: int, info: dict, ang_deg: np.ndarray, tolerance: float,
    action: float | None = None, reward: float | None = None,
    terminated: bool = False, truncated: bool = False,
) -> dict:
    return {
        "episode": episode,
        "seed": seed,
        "step": int(info["elapsed_steps"]),
        "sim_time_s": _finite(info["sim_time"]),
        "cart_position_m": _finite(info["cart_position"]),
        "cart_velocity_m_s": _finite(info["cart_velocity"]),
        **dict(zip(ANGLE_KEYS, map(_finite, ang_deg), strict=True)),
        **dict(zip(RATE_KEYS, map(_finite, info["abs_angular_velocities"]), strict=True)),
        "action_normalized": action,
        "force_n": _finite(info["force"]),
        "reward": None if reward is None else _finite(reward),
        "in_balance_band": int(_in_balance_band(ang_deg, tolerance)),
        "terminated": int(terminated),
        "truncated": int(truncated),
        "failure_reason": info["failure_reason"],
    }


def run_episode(
    env: TriplePendulumEnv, policy: Policy, *, episode: int, seed: int,
    tolerance_deg: float, required_steps: int, on_step: Callable[[dict], object] | None = None,
) -> dict:
    """A pass requires surviving the evaluation and ending with the required in-band streak."""
    obs, info = env.reset(seed=seed)
    initial_angles = np.rad2deg(info["abs_angles"])
    initial_cart = float(info["cart_position"])
    if on_step:
        on_step(_sample(episode, seed, info, initial_angles, tolerance_deg))
    angles = [[], [], []]
    cart_positions: list[float] = []
    commands: list[float] = []
    rewards: list[float] = []
    streak = best_streak = 0
    bad_state_rows = 0
    terminated = truncated = False
    while not (terminated or truncated):
        raw = np.asarray(policy(obs), dtype=np.float32)
        if raw.shape != env.action_space.shape or not np.all(np.isfinite(raw)):
            raise ValueError(f"Invalid policy action for eval seed {seed}: {raw!r}.")
        action = np.clip(raw, env.action_space.low, env.action_space.high)
        command = float(action[0])
        obs, reward, terminated, truncated, info = env.step(action)
        ang_deg = np.rad2deg(info["abs_angles"])
        cart = float(info["cart_position"])
        streak = streak + 1 if _in_balance_band(ang_deg, tolerance_deg) else 0
        best_streak = max(best_streak, streak)
        bad_state_rows += int(not np.isfinite(cart) or not np.all(np.isfinite(ang_deg)))
        for component, series in zip(ang_deg, angles, strict=True):
            series.append(float(component))
        cart_positions.append(cart)
        commands.append(command)
        rewards.append(float(reward))
        if on_step:
            on_step(_sample(episode, seed, info, ang_deg, tolerance_deg, command, reward, terminated, truncated))
    return {
        "episode": episode,
        "seed": seed,
        "success": int(truncated and not terminated and streak >= required_steps),
        "terminated": int(terminated),
        "truncated": int(truncated),
        "failure_reason": info["failure_reason"],
        "steps": len(commands),
        "duration_s": len(commands) * env.dt,
        "end_in_band_s": streak * env.dt,
        "max_continuous_in_band_s": best_streak * env.dt,
        "initial_cart_position_m": _finite(initial_cart),
        "cart_max_abs_m": _stat(cart_positions, lambda x: np.max(np.abs(x))),
        "cart_rms_m": _stat(cart_positions, _rms),
        **{f"rod{i}_initial_angle_deg": _finite(x) for i, x in enumerate(initial_angles, 1)},
        **{f"rod{i}_max_abs_angle_deg": _stat(series, lambda x: np.max(np.abs(x)))
           for i, series in enumerate(angles, 1)},
        **{f"rod{i}_rms_angle_deg": _stat(series, _rms) for i, series in enumerate(angles, 1)},
        "mean_abs_action": float(np.mean(np.abs(commands))),
        "action_saturation_fraction": float(np.mean(np.abs(commands) >= 0.99)),
        "episode_return": _finite(sum(rewards)),
        "nonfinite_state_steps": bad_state_rows,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_policy(args: argparse.Namespace, env: TriplePendulumEnv) -> tuple[Policy, dict]:
    if args.controller == "zero":
        return lambda _: np.zeros(env.action_space.shape, dtype=np.float32), {}
    if args.controller == "lqr":
        from .control import LQRController
        return LQRController.from_env(env), {}

    from stable_baselines3 import PPO

    checkpoint = args.checkpoint
    metadata_path = checkpoint.with_suffix(".train.json")
    record = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    mode = record.get("policy_mode", "direct") if args.policy_mode == "auto" else args.policy_mode
    if mode not in {"direct", "residual"}:
        raise ValueError(f"Unknown policy_mode in {metadata_path}: {mode!r}.")
    model = PPO.load(checkpoint, device="cpu")

    def direct(obs: np.ndarray) -> np.ndarray:
        return model.predict(obs, deterministic=True)[0]

    metadata = {"checkpoint": str(checkpoint), "checkpoint_sha256": _sha256(checkpoint),
                "policy_mode": mode, "training_metadata_found": metadata_path.is_file()}
    if mode == "direct":
        return direct, metadata
    from .control import LQRController, residual_action

    gain = args.residual_gain if args.residual_gain is not None else record.get("residual_gain")
    gain = 0.25 if gain is None else float(gain)
    if not math.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError("Residual gain must be finite and in [0, 1].")
    lqr = LQRController.from_env(env)
    metadata["residual_gain"] = gain
    return lambda obs: residual_action(lqr(obs), direct(obs), gain), metadata


def _versions() -> dict:
    versions = {}
    for distribution in ("numpy", "gymnasium", "mujoco", "stable-baselines3", "torch", "scipy"):
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            pass
    return versions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an upright-start triple pendulum in MuJoCo.")
    parser.add_argument("--controller", choices=["zero", "lqr", "ppo"], default="zero")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local Stable-Baselines3 PPO .zip.")
    parser.add_argument("--policy-mode", choices=["auto", "direct", "residual"], default="auto",
                        help="Auto reads the sibling .train.json; absent metadata defaults to direct PPO.")
    parser.add_argument("--residual-gain", type=float, help="Override the trained residual gain.")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2027, help="First of consecutive held-out reset seeds.")
    parser.add_argument("--reset-scale", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--success-angle-deg", type=float, default=10.0)
    parser.add_argument("--hold-seconds", type=float, default=5.0,
                        help="Consecutive simulated duration in-band at the end of a completed trial.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval"))
    parser.add_argument("--overwrite", action="store_true", help="Replace existing evaluation exports.")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0 or args.max_steps < 1:
        parser.error("--episodes and --max-steps must be positive and --seed non-negative.")
    if not math.isfinite(args.reset_scale) or args.reset_scale < 0:
        parser.error("--reset-scale must be non-negative and finite.")
    if not math.isfinite(args.success_angle_deg) or not 0 < args.success_angle_deg <= 180:
        parser.error("--success-angle-deg must be in (0, 180].")
    if not math.isfinite(args.hold_seconds) or args.hold_seconds <= 0:
        parser.error("--hold-seconds must be positive and finite.")
    if args.controller == "ppo" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--controller ppo requires an existing --checkpoint.")
    if args.controller != "ppo" and (args.checkpoint is not None or args.policy_mode != "auto"
                                    or args.residual_gain is not None):
        parser.error("Checkpoint and policy options only apply to --controller ppo.")
    paths = [args.output_dir / name for name in ("summary.json", "episodes.csv", "trajectory.csv")]
    if not args.overwrite and any(path.exists() for path in paths):
        parser.error("Evaluation outputs already exist; choose a new --output-dir or use --overwrite.")

    env = TriplePendulumEnv(render_mode=None, reset_scale=args.reset_scale, max_steps=args.max_steps)
    try:
        required_steps = max(1, math.ceil(args.hold_seconds / env.dt - 1e-10))
        if required_steps > args.max_steps:
            parser.error("--hold-seconds exceeds the episode duration; shorten the hold or increase --max-steps.")
        policy, policy_metadata = _build_policy(args, env)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        seeds = list(range(args.seed, args.seed + args.episodes))
        with paths[2].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=TRAJECTORY_FIELDS)
            writer.writeheader()
            rows = [run_episode(env, policy, episode=i, seed=seed, tolerance_deg=args.success_angle_deg,
                                required_steps=required_steps, on_step=writer.writerow)
                    for i, seed in enumerate(seeds, 1)]
        with paths[1].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        successes = sum(row["success"] for row in rows)
        summary = {
            "schema_version": 1,
            "scope": "MuJoCo simulation only; upright-start balance; no swing-up or physical hardware validation.",
            "controller": args.controller,
            **policy_metadata,
            "episodes": args.episodes,
            "reset_seeds": seeds,
            "reset_scale": args.reset_scale,
            "step_seconds": env.dt,
            "max_steps": args.max_steps,
            "cart_limit_m": env.cart_limit,
            "angle_limit_deg": math.degrees(env.angle_limit),
            "max_force_n": env.max_force,
            "success_angle_deg": args.success_angle_deg,
            "hold_seconds_requested": args.hold_seconds,
            "hold_steps": required_steps,
            "success_definition": "Complete the time limit without termination, and end with all three absolute rod "
                                  "angles in the specified band for at least the last hold_steps sampled transitions.",
            "successes": successes,
            "success_rate": successes / args.episodes,
            "success_rate_wilson_95": wilson_interval(successes, args.episodes),
            "failure_reasons": dict(sorted(Counter(row["failure_reason"] for row in rows
                                                   if row["failure_reason"]).items())),
            "mean_survival_seconds": float(np.mean([row["duration_s"] for row in rows])),
            "mean_episode_action_saturation_fraction": float(
                np.mean([row["action_saturation_fraction"] for row in rows])),
            "dependencies": _versions(),
        }
        paths[0].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    finally:
        env.close()
    print(f"Simulation ({args.controller}): {successes}/{args.episodes} passed. Results: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
