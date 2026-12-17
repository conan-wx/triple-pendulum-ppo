"""Run the checked-in simulation protocols and retain command/output provenance."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("mujoco", "gymnasium", "numpy", "scipy", "stable-baselines3", "torch")
TEST_SEED = "202700"
EVAL_FILES = ("summary.json", "episodes.csv", "trajectory.csv")
PUBLISHED_DIRECT = Path("evidence/sim/direct/policy/direct_262k_seed23.zip")
PUBLISHED_RESIDUAL = Path("evidence/sim/residual/policy/residual_32k_seed23.zip")


@dataclass(frozen=True)
class Step:
    name: str
    arguments: tuple[str, ...]
    outputs: tuple[Path, ...]


def evaluate(root, name, controller, *, checkpoint=None, scale="1"):
    out = root / name
    args = (
        "-m", "pendulum.evaluate", "--controller", controller, "--episodes", "20",
        "--seed", TEST_SEED, "--reset-scale", scale, "--max-steps", "500",
        "--success-angle-deg", "10", "--hold-seconds", "5", "--output-dir", out.as_posix(),
    )
    if checkpoint is not None:
        args += ("--checkpoint", checkpoint.as_posix())
    return Step(name, args, tuple(out / name for name in EVAL_FILES))


def train(root, mode, count):
    output = root / "policies" / f"{mode}.zip"
    args = (
        "-m", "pendulum.train", "--mode", mode, "--timesteps", count,
        "--n-envs", "4", "--n-steps", "256", "--n-epochs", "10", "--batch-size", "64",
        "--learning-rate", "0.0003", "--seed", "23", "--max-steps", "500",
        "--reset-scale", "1", "--torch-threads", "1", "--output", output.as_posix(),
        "--verbose",
    )
    if mode == "residual":
        args += ("--residual-gain", "0.25")
    return Step(f"train-{mode}", args, (output, output.with_suffix(".train.json")))


def long_steps(root, terminal_ppo=False, known_delay=False):
    checkpoint = root / "policies" / "swingup-seed0.npz"
    terminal = ("--terminal-ppo", PUBLISHED_DIRECT.as_posix()) if terminal_ppo else ()
    compensation = ("--compensate-known-delay",) if known_delay else ()
    steps = [Step(
        "plan-swingup",
        ("-m", "pendulum.swingup_plan", "--output", checkpoint.as_posix(),
         "--seed", "0", "--knots", "120", "--block", "4", "--iterations", "150"),
        (checkpoint,),
    )]
    for scenario in (("latency", "combined") if known_delay else ("all",)):
        out = root / ("acceptance" if scenario == "all" else scenario)
        steps.append(Step(
            f"accept-{scenario}",
            ("-m", "pendulum.acceptance", "--controller", "tracker",
             "--checkpoint", checkpoint.as_posix(), "--scenario", scenario,
             "--seed", "311100", "--variants", "8", "--reset-scale", "1",
             "--acquire-seconds", "15", "--hold-seconds", "65", "--angle-limit-deg", "10",
             "--output-dir", out.as_posix(), *terminal, *compensation),
            tuple(out / name for name in ("summary.json", "episodes.csv", "trajectory.csv.gz")),
        ))
    return steps


def select_steps(profile, root):
    if profile in {"long", "long-ppo", "long-known-delay"}:
        return long_steps(root, terminal_ppo=profile == "long-ppo",
                          known_delay=profile == "long-known-delay")
    base = [evaluate(root, "zero", "zero"), evaluate(root, "lqr", "lqr")]
    if profile == "baseline":
        return base
    base.append(evaluate(root, "lqr-double-reset", "lqr", scale="2"))
    if profile == "reference":
        direct = train(root, "direct", "262144")
        residual = train(root, "residual", "32768")
        base.extend((direct, residual))
        checkpoints = (direct.outputs[0], residual.outputs[0])
    else:
        checkpoints = (PUBLISHED_DIRECT, PUBLISHED_RESIDUAL)
    base.extend((
        evaluate(root, "direct", "ppo", checkpoint=checkpoints[0]),
        evaluate(root, "residual", "ppo", checkpoint=checkpoints[1]),
        evaluate(root, "direct-double-reset", "ppo", checkpoint=checkpoints[0], scale="2"),
    ))
    return base


def sha256(path):
    with (REPO / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_files(profile):
    paths = [
        "requirements.txt", "scripts/reproduce.py", "pendulum/__init__.py",
        "pendulum/env.py", "pendulum/control.py", "pendulum/evaluate.py",
        "pendulum/assets/triple_pendulum.xml",
    ]
    if profile == "reference":
        paths.append("pendulum/train.py")
    if profile in {"long", "long-ppo", "long-known-delay"}:
        paths.extend([
            "pendulum/acceptance.py", "pendulum/swingup.py",
            "pendulum/swingup_plan.py", "pendulum/swingup_control.py",
        ])
    if profile == "long-known-delay":
        paths.append("pendulum/swingup_delay.py")
    return {path: sha256(path) for path in sorted(paths)}


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dependency_versions():
    result = {}
    for package in DEPENDENCIES:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_manifest(path, manifest):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def out_hashes(outputs):
    return {path.as_posix(): sha256(path) for path in outputs if (REPO / path).is_file()}


@contextmanager
def run_lock(root):
    folder = REPO / root
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".reproduce.lock"
    try:
        lock = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise ValueError("Run directory is in use or has a stale lock; use a new --output-root.") from exc
    try:
        lock.close()
        yield
    finally:
        path.unlink(missing_ok=True)


def execute(root, profile, steps, resume):
    manifest_path = REPO / root / "manifest.json"
    inputs = {
        "profile": profile,
        "scope": ("MuJoCo simulation; automatic swing-up and extended hold; no physical validation."
                  if profile in {"long", "long-ppo", "long-known-delay"} else "MuJoCo simulation; near-upright start; no physical validation."),
        "source_hashes": input_files(profile),
        "installed_dependencies": dependency_versions(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "commands": {step.name: ["python", *step.arguments] for step in steps},
    }
    if profile in {"release-replay", "long-ppo"}:
        policies = (PUBLISHED_DIRECT, PUBLISHED_RESIDUAL) if profile == "release-replay" else (PUBLISHED_DIRECT,)
        inputs["published_policy_hashes"] = out_hashes(
            [part for policy in policies for part in (policy, policy.with_suffix(".train.json"))]
        )
        if len(inputs["published_policy_hashes"]) != 2 * len(policies):
            raise ValueError("The selected protocol requires published weights and their metadata.")
    if manifest_path.exists():
        if not resume:
            raise ValueError("Run already exists. Use --resume or a different --output-root.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["inputs"] != inputs:
            raise ValueError("Inputs or versions changed since the original run; use a new output root.")
    else:
        if resume:
            raise ValueError("No run manifest to resume; start without --resume.")
        (REPO / root / "logs").mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": 1,
            "commit_at_start": git_revision(),
            "started_utc": now_utc(),
            "inputs": inputs,
            "steps": {},
        }
        write_manifest(manifest_path, manifest)
    for step in steps:
        previous = manifest["steps"].get(step.name, {})
        actual = out_hashes(step.outputs)
        if previous.get("status") == "complete":
            if previous.get("outputs_sha256") != actual:
                raise ValueError(f"{step.name}: completed output missing or changed; use a new run root.")
            print(f"Checked existing {step.name}", flush=True)
            continue
        if actual:
            raise ValueError(f"{step.name}: unverified partial outputs exist; preserve these and use a new run root.")
        attempts = previous.get("attempts", 0) + 1
        log_path = root / "logs" / f"{step.name}.{attempts}.log"
        state = {
            "status": "running",
            "started_utc": now_utc(),
            "attempts": attempts,
            "log": log_path.as_posix(),
        }
        manifest["steps"][step.name] = state
        write_manifest(manifest_path, manifest)
        print(f"Running {step.name}; see {log_path.as_posix()}", flush=True)
        start = time.monotonic()
        try:
            with (REPO / log_path).open("xb") as log:
                status = subprocess.run(
                    [sys.executable, *step.arguments],
                    cwd=REPO,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            actual = out_hashes(step.outputs)
            state["return_code"] = status
            state["outputs_sha256"] = actual
            state["status"] = "complete" if status == 0 and len(actual) == len(step.outputs) else "failed"
        except KeyboardInterrupt:
            state["status"] = "interrupted"
            raise
        finally:
            state["seconds"] = round(time.monotonic() - start, 3)
            state["ended_utc"] = now_utc()
            write_manifest(manifest_path, manifest)
        if state["status"] != "complete":
            raise ValueError(f"{step.name} did not finish and verify all output files. See {log_path}.")
    print(f"Completed {profile}. Manifest: {root.as_posix()}/manifest.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("baseline", "release-replay", "reference", "long", "long-ppo", "long-known-delay"))
    parser.add_argument("--output-root", type=Path, help="Separate output directory below runs/.")
    parser.add_argument("--plan", action="store_true", help="Print commands without running them.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed steps with matching hashes.")
    args = parser.parse_args(argv)
    full = (REPO / (args.output_root or Path("runs") / f"reproduce-{args.profile}")).resolve()
    if not full.is_relative_to(REPO / "runs") or full == REPO / "runs":
        parser.error("--output-root must be a subdirectory of runs/ within this checkout.")
    root = full.relative_to(REPO)
    steps = select_steps(args.profile, root)
    if args.plan:
        for step in steps:
            print(shlex.join(("python", *step.arguments)))
        return
    try:
        with run_lock(root):
            execute(root, args.profile, steps, args.resume)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"reproduce: {exc}\n")


if __name__ == "__main__":
    main()
