"""Tests for held-out evaluation criteria and reproducible local exports."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pendulum.env import TriplePendulumEnv
from pendulum.evaluate import main, run_episode, wilson_interval


def zero_policy(_: np.ndarray):
    return np.zeros(1, dtype=np.float32)


class EvaluationTests(unittest.TestCase):
    def test_wilson_interval_known_cases(self):
        low, high = wilson_interval(5, 10)
        self.assertAlmostEqual(low, 0.236593, places=6)
        self.assertAlmostEqual(high, 0.763407, places=6)
        self.assertEqual(wilson_interval(0, 10)[0], 0)
        self.assertEqual(wilson_interval(10, 10)[1], 1)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)

    def test_exact_upright_passes_and_initial_row_has_no_command(self):
        env = TriplePendulumEnv(reset_scale=0, max_steps=10)
        self.addCleanup(env.close)
        samples = []
        metrics = run_episode(env, zero_policy, episode=1, seed=2027, tolerance_deg=10,
                              required_steps=10, on_step=samples.append)
        self.assertEqual(metrics["success"], 1)
        self.assertEqual(metrics["steps"], 10)
        self.assertAlmostEqual(metrics["end_in_band_s"], 0.1)
        self.assertEqual(metrics["action_saturation_fraction"], 0)
        self.assertEqual(len(samples), 11)
        self.assertIsNone(samples[0]["action_normalized"])
        self.assertEqual(samples[1]["action_normalized"], 0)
        self.assertEqual(samples[-1]["truncated"], 1)

    def test_completed_trial_can_fail_angle_requirement(self):
        env = TriplePendulumEnv(max_steps=4)
        self.addCleanup(env.close)
        metrics = run_episode(env, zero_policy, episode=1, seed=2027, tolerance_deg=1e-9,
                              required_steps=4)
        self.assertEqual(metrics["success"], 0)
        self.assertEqual(metrics["truncated"], 1)
        self.assertIsNone(metrics["failure_reason"])

    def test_nonfinite_action_raises(self):
        env = TriplePendulumEnv(max_steps=2)
        self.addCleanup(env.close)
        with self.assertRaisesRegex(ValueError, "Invalid policy action"):
            run_episode(env, lambda _: np.array([np.nan]), episode=1, seed=2027,
                        tolerance_deg=10, required_steps=1)

    def test_export_contains_units_seeds_and_reproducible_data(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            paths = [Path(directory) / name for name in ("first", "second")]
            arguments = ["--controller", "zero", "--episodes", "3", "--seed", "2043",
                         "--max-steps", "10", "--hold-seconds", ".1"]
            for out in paths:
                self.assertEqual(main([*arguments, "--output-dir", str(out)]), 0)
            for name in ("summary.json", "episodes.csv", "trajectory.csv"):
                self.assertEqual((paths[0] / name).read_bytes(), (paths[1] / name).read_bytes())
            summary = json.loads((paths[0] / "summary.json").read_text())
            self.assertEqual(summary["reset_seeds"], [2043, 2044, 2045])
            self.assertEqual(summary["hold_steps"], 10)
            self.assertEqual(summary["successes"], 3)
            with (paths[0] / "trajectory.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertIn("rod3_abs_angle_deg", reader.fieldnames)
                self.assertIn("force_n", reader.fieldnames)
                self.assertEqual(len(list(reader)), 33)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main([*arguments, "--output-dir", str(paths[0])])
            self.assertEqual(cm.exception.code, 2)

    def test_horizon_must_allow_requested_hold(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            main(["--max-steps", "10", "--hold-seconds", "5"])
        self.assertEqual(cm.exception.code, 2)
