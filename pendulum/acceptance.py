"""Independent MuJoCo acceptance test: swing up from hanging rest and hold."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .evaluate import _finite, _sha256, _versions, wilson_interval

STATE_NAMES = ("x_m", "q1_rad", "q2_rad", "q3_rad", "dx_m_s", "dq1_rad_s", "dq2_rad_s", "dq3_rad_s")
NOISE_STD = (0.0005, *(math.radians(0.10),) * 3, 0.005, *(math.radians(0.50),) * 3)


@dataclass(frozen=True)
class Scenario:
    name: str
    cart_friction_scale: float = 1.0
    hinge_friction_scale: float = 1.0
    action_delay_steps: int = 0
    observation_noise_std: tuple[float, ...] = (0.0,) * 8


SCENARIOS = {
    scenario.name: scenario for scenario in (
        Scenario("nominal"),
        Scenario("friction", cart_friction_scale=1.5, hinge_friction_scale=1.5),
        Scenario("latency", action_delay_steps=2),
        Scenario("noise", observation_noise_std=NOISE_STD),
        Scenario(
            "combined", cart_friction_scale=1.5, hinge_friction_scale=1.5,
            action_delay_steps=2, observation_noise_std=NOISE_STD,
        ),
    )
}


@dataclass
class HoldJudge:
    """Qualifying time runs from the first to the last consecutive valid sample."""

    acquire_steps: int
    hold_intervals: int
    angle_limit_deg: float
    cart_limit_m: float
    last_step: int | None = None
    streak_start: int | None = None
    first_in_band_step: int | None = None
    best_intervals: int = 0
    acquired_step: int | None = None
    passed_step: int | None = None

    def observe(self, step: int, cart_position: float, abs_angles_deg: np.ndarray,
                failed: bool = False, full_step_inside: bool = True) -> bool:
        valid = bool(not failed and np.isfinite(cart_position) and abs(cart_position) <= self.cart_limit_m
                     and np.all(np.isfinite(abs_angles_deg))
                     and np.all(np.abs(abs_angles_deg) <= self.angle_limit_deg))
        if not valid or not full_step_inside or (self.last_step is not None and step != self.last_step + 1):
            self.streak_start = None
        self.last_step = step
        if not valid:
            return False
        if self.first_in_band_step is None:
            self.first_in_band_step = step
        if self.streak_start is None:
            self.streak_start = step
        intervals = step - self.streak_start
        self.best_intervals = max(self.best_intervals, intervals)
        if self.streak_start <= self.acquire_steps and intervals >= self.hold_intervals:
            self.acquired_step = self.streak_start
            self.passed_step = step
        return True


def true_angles_deg(state: np.ndarray) -> np.ndarray:
    """Convert three relative angles to wrapped absolute angles, upright=0°."""
    absolute = np.cumsum(np.asarray(state, dtype=np.float64)[1:4])
    return np.rad2deg(np.arctan2(np.sin(absolute), np.cos(absolute)))


def _true_state(env) -> np.ndarray:
    # Read physical simulation state, never the perturbed observation sent to the policy.
    return np.concatenate((env.data.qpos, env.data.qvel))


def _as_action(action) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32)
    if arr.shape != (1,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"controller must emit one finite normalized action, got {arr!r}")
    return np.clip(arr, -1, 1)


def _ticks_ceil(seconds: float, dt: float) -> int:
    return max(0, math.ceil(seconds / dt - 1e-10))


def _ticks_floor(seconds: float, dt: float) -> int:
    return max(0, math.floor(seconds / dt + 1e-10))


TRAJECTORY_FIELDS = [
    "scenario", "start", "seed", "step", "time_s",
    *(f"true_{key}" for key in STATE_NAMES), *(f"measured_{key}" for key in STATE_NAMES),
    "rod1_abs_angle_deg", "rod2_abs_angle_deg", "rod3_abs_angle_deg",
    "controller_phase", "commanded_action", "applied_force_n", "in_band", "upright_integration_intervals",
    "terminated", "truncated", "failure_reason",
]


def run_trial(
    env, control: Callable[[np.ndarray], np.ndarray], *, scenario: str, start: str,
    seed: int, reset_scale: float, acquire_seconds: float, hold_seconds: float,
    angle_limit_deg: float, on_step: Callable[[dict], object] | None = None,
) -> dict:
    dt = env.dt
    judge = HoldJudge(_ticks_floor(acquire_seconds, dt), _ticks_ceil(hold_seconds, dt),
                      angle_limit_deg, env.cart_limit)
    obs, info = env.reset(seed=seed, options={"reset_scale": reset_scale})
    reset_controller = getattr(control, "reset", None)
    if reset_controller is not None:
        reset_controller()
    initial_state = _true_state(env)
    terminated = truncated = False
    command = None
    step = saturated = 0
    cart_peak = 0.0
    phase = "no_sustained_hold"
    cap = judge.acquire_steps + judge.hold_intervals
    while True:
        state = _true_state(env)
        angles = true_angles_deg(state)
        cart = float(state[0])
        if math.isfinite(cart):
            cart_peak = max(cart_peak, abs(cart))
        integration_intervals = int(info["upright_substeps"])
        valid = judge.observe(step, cart, angles, terminated,
                              full_step_inside=step == 0 or integration_intervals >= env.frame_skip)
        if on_step is not None:
            on_step({
                "scenario": scenario, "start": start, "seed": seed, "step": step,
                "time_s": _finite(env.data.time),
                **dict(zip((f"true_{key}" for key in STATE_NAMES), map(_finite, state), strict=True)),
                **dict(zip((f"measured_{key}" for key in STATE_NAMES), map(_finite, obs), strict=True)),
                **dict(zip(("rod1_abs_angle_deg", "rod2_abs_angle_deg", "rod3_abs_angle_deg"),
                           map(_finite, angles), strict=True)),
                "controller_phase": getattr(control, "phase", None),
                "commanded_action": command,
                "applied_force_n": None if command is None else _finite(info["force"]),
                "in_band": int(valid), "upright_integration_intervals": integration_intervals,
                "terminated": int(terminated), "truncated": int(truncated),
                "failure_reason": info.get("failure_reason"),
            })
        if judge.passed_step is not None:
            phase = "passed"
            break
        if terminated:
            phase = info.get("failure_reason") or "environment_terminated"
            break
        if step >= judge.acquire_steps and judge.streak_start is None:
            phase = "acquisition_deadline" if judge.first_in_band_step is None else "no_sustained_hold"
            break
        if step >= cap or truncated:
            break
        action = _as_action(control(obs))
        command = float(action[0])
        obs, _, terminated, truncated, info = env.step(action)
        saturated += int(abs(float(info["force"])) >= 0.99 * env.max_force)
        step += 1
    capture_step = getattr(control, "capture_step", None)
    return {
        "scenario": scenario, "start": start, "seed": seed, "reset_scale": reset_scale,
        "controller_final_phase": getattr(control, "phase", None),
        "controller_capture_seconds": None if capture_step is None else capture_step * dt,
        "terminal_control_seconds": None if capture_step is None else (step - capture_step) * dt,
        "success": int(phase == "passed"), "result": phase, "steps": step, "elapsed_seconds": step * dt,
        "first_in_band_seconds": None if judge.first_in_band_step is None else judge.first_in_band_step * dt,
        "acquisition_seconds": None if judge.acquired_step is None else judge.acquired_step * dt,
        "longest_contiguous_sampled_seconds": judge.best_intervals * dt,
        "cart_peak_abs_m": cart_peak, "applied_action_saturation_fraction": saturated / step if step else None,
        **dict(zip((f"initial_{key}" for key in STATE_NAMES), map(_finite, initial_state), strict=True)),
    }


def _trial_summary(rows: list[dict]) -> dict:
    exact = next(row for row in rows if row["start"] == "exact_hanging_rest")
    varied = [row for row in rows if row["start"] == "seeded_hanging_rest"]
    successes = sum(row["success"] for row in varied)
    return {
        "exact_hanging_rest": exact,
        "seeded_hanging_rest": {
            "successes": successes,
            "trials": len(varied),
            "success_rate": successes / len(varied) if varied else None,
            "wilson_95": wilson_interval(successes, len(varied)) if varied else None,
            "results": dict(sorted(Counter(row["result"] for row in varied).items())),
        },
    }


def _make_controller(args, env, known_delay_steps: int = 0):
    if args.controller == "zero":
        return lambda _: np.zeros(1, dtype=np.float32)
    if args.controller == "lqr":
        from .control import LQRController

        return LQRController.from_env(env)
    # Construct on the nominal model, not on the evaluation scenario's model.
    # Robustness means a fixed policy, not one retuned to each condition.
    from .swingup_control import SwingUpController

    terminal = None
    if args.terminal_ppo is not None:
        from stable_baselines3 import PPO

        model = PPO.load(args.terminal_ppo, device="cpu")

        def terminal(obs):
            return model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)[0]

    if known_delay_steps:
        from .swingup_delay import DelayCompensatedSwingUp

        return DelayCompensatedSwingUp.from_env(
            env, checkpoint=args.checkpoint, calibrated_delay_steps=known_delay_steps,
            terminal_policy=terminal,
        )
    return SwingUpController.from_env(env, checkpoint=args.checkpoint, terminal_policy=terminal)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("zero", "lqr", "tracker"), default="tracker")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local swing-up trajectory/tracking artifact.")
    parser.add_argument("--terminal-ppo", type=Path,
                        help="Trusted standalone direct PPO .zip for the terminal phase only, with its .train.json.")
    parser.add_argument("--compensate-known-delay", action="store_true",
                        help="Use explicit declared actuator delay with a nominal predictor; a separate experiment.")
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--variants", type=int, default=8, help="Near-hanging zero-velocity trials per scenario.")
    parser.add_argument("--seed", type=int, default=311100, help="Seed reserved for exact start; variants use seed+1 onward.")
    parser.add_argument("--reset-scale", type=float, default=1.0, help="Scale applied only to seeded start positions.")
    parser.add_argument("--acquire-seconds", type=float, default=15.0)
    parser.add_argument("--hold-seconds", type=float, default=65.0)
    parser.add_argument("--angle-limit-deg", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/long-acceptance"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.variants < 0 or args.seed < 0:
        parser.error("Require non-negative --variants and --seed.")
    finite_positive = (args.reset_scale, args.acquire_seconds, args.hold_seconds, args.angle_limit_deg)
    if not all(math.isfinite(value) and value > 0 for value in finite_positive):
        parser.error("Reset scale, times and angle limit must be finite and positive.")
    if args.angle_limit_deg >= 180:
        parser.error("--angle-limit-deg must be below 180.")
    if args.controller == "tracker" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--controller tracker requires an existing --checkpoint.")
    if args.controller != "tracker" and (args.checkpoint is not None or args.terminal_ppo is not None
                                        or args.compensate_known_delay):
        parser.error("Checkpoint, terminal PPO and delay compensation require --controller tracker.")
    terminal_metadata = None
    if args.terminal_ppo is not None:
        sidecar = args.terminal_ppo.with_suffix(".train.json")
        if args.terminal_ppo.suffix != ".zip" or not args.terminal_ppo.is_file() or not sidecar.is_file():
            parser.error("--terminal-ppo needs an existing .zip and its sibling .train.json.")
        try:
            terminal_metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            parser.error(f"Could not read terminal PPO metadata: {error}.")
        if not isinstance(terminal_metadata, dict) or terminal_metadata.get("policy_mode") != "direct":
            parser.error("--terminal-ppo requires a stand-alone direct PPO policy, not LQR residual PPO.")
    paths = [args.output_dir / name for name in ("summary.json", "episodes.csv", "trajectory.csv.gz")]
    if not args.overwrite and any(path.exists() for path in paths):
        parser.error("Evaluation outputs already exist; choose a different path or use --overwrite.")

    from .swingup import TriplePendulumSwingupEnv

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    trials = [("exact_hanging_rest", args.seed, 0.0),
              *(("seeded_hanging_rest", args.seed + i + 1, args.reset_scale) for i in range(args.variants))]
    baseline = TriplePendulumSwingupEnv()
    try:
        dt = baseline.dt
        integration_dt = float(baseline.model.opt.timestep)
        controllers = {0: _make_controller(args, baseline)}
    finally:
        baseline.close()
    step_cap = _ticks_floor(args.acquire_seconds, dt) + _ticks_ceil(args.hold_seconds, dt)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, reports = [], {}
    with paths[2].open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=TRAJECTORY_FIELDS)
            writer.writeheader()
            for name in names:
                scenario = SCENARIOS[name]
                params = asdict(scenario)
                del params["name"]
                declared_delay = scenario.action_delay_steps if args.compensate_known_delay else 0
                if declared_delay not in controllers:
                    nominal = TriplePendulumSwingupEnv()
                    try:
                        controllers[declared_delay] = _make_controller(args, nominal, declared_delay)
                    finally:
                        nominal.close()
                controller = controllers[declared_delay]
                env = TriplePendulumSwingupEnv(
                    **params, max_steps=step_cap, angle_threshold_deg=args.angle_limit_deg,
                    # Independent judge is authoritative; don't stop early on the env's success flag.
                    hold_seconds=args.acquire_seconds + args.hold_seconds + 1.0,
                )
                try:
                    scenario_rows = []
                    for start, seed, scale in trials:
                        result = run_trial(
                            env, controller, scenario=name, start=start, seed=seed, reset_scale=scale,
                            acquire_seconds=args.acquire_seconds, hold_seconds=args.hold_seconds,
                            angle_limit_deg=args.angle_limit_deg, on_step=writer.writerow,
                        )
                        scenario_rows.append(result)
                    rows.extend(scenario_rows)
                    reports[name] = {
                        "configuration": params,
                        "actual_dof_damping": env.model.dof_damping.tolist(),
                        "actual_dof_frictionloss": env.model.dof_frictionloss.tolist(),
                        "cart_limit_m": env.cart_limit,
                        "action_delay_s": scenario.action_delay_steps * dt,
                        "compensated_known_delay_steps": declared_delay,
                        **_trial_summary(scenario_rows),
                    }
                finally:
                    env.close()
    with paths[1].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "scope": "MuJoCo only: automatic swing-up from exact/seeded hanging rest and sampled upright hold.",
        "controller": args.controller,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": _sha256(args.checkpoint) if args.checkpoint else None,
        "controller_architecture": (
            "nominal planned swing-up + TVLQR tracking + direct PPO terminal" if args.terminal_ppo else
            "nominal planned swing-up + TVLQR tracking + LQR terminal" if args.controller == "tracker" else
            args.controller
        ),
        "known_delay_compensation": args.compensate_known_delay,
        "terminal_ppo": (
            {"checkpoint": str(args.terminal_ppo), "sha256": _sha256(args.terminal_ppo),
             "training_metadata": terminal_metadata} if args.terminal_ppo else None
        ),
        "request": {
            "acquire_seconds_max": args.acquire_seconds,
            "hold_seconds_min": args.hold_seconds,
            "angle_limit_deg_abs": args.angle_limit_deg,
            "control_period_s": dt,
            "integrator_timestep_s": integration_dt,
            "step_cap": step_cap,
            "required_consecutive_intervals": _ticks_ceil(args.hold_seconds, dt),
            "reset_seeds_and_scales": trials,
            "starts": "Exact zero-velocity downward configuration, plus seeded small position-only offsets.",
            "success_rule": "A valid run acquires by the deadline and remains in bounds and within the "
                            "absolute angle band at every control sample and every intervening integrator "
                            "sample for at least the hold period.",
        },
        "scenarios": reports,
        "dependencies": _versions(),
    }
    paths[0].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, report in reports.items():
        variants = report["seeded_hanging_rest"]
        print(f"{name}: exact {report['exact_hanging_rest']['result']}, "
              f"seeded {variants['successes']}/{variants['trials']} passed")
    print(f"Results: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
