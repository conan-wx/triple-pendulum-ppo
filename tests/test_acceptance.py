"""Tests of the independent long-hold criterion and hanging-rest integration."""
from __future__ import annotations

import contextlib
import csv
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pendulum.acceptance import HoldJudge, SCENARIOS, main, true_angles_deg
from pendulum.swingup import TriplePendulumSwingupEnv

UPRIGHT = np.zeros(3)


class AcceptanceTests(unittest.TestCase):
    def test_hold_requires_number_of_intervals_not_samples(self):
        judge = HoldJudge(acquire_steps=2, hold_intervals=3, angle_limit_deg=10, cart_limit_m=0.8)
        judge.observe(2, 0.0, UPRIGHT)
        judge.observe(3, 0.0, UPRIGHT)
        judge.observe(4, 0.0, UPRIGHT)
        self.assertIsNone(judge.passed_step)
        judge.observe(5, 0.0, UPRIGHT)
        self.assertEqual(judge.passed_step, 5)
        self.assertEqual(judge.acquired_step, 2)

    def test_out_of_bound_and_integration_gap_restart_timer(self):
        judge = HoldJudge(acquire_steps=20, hold_intervals=2, angle_limit_deg=10, cart_limit_m=0.8)
        judge.observe(0, 0.0, UPRIGHT)
        judge.observe(1, 0.0, UPRIGHT)
        judge.observe(2, 0.0, UPRIGHT, full_step_inside=False)
        self.assertIsNone(judge.passed_step)
        judge.observe(3, 0.81, UPRIGHT)
        judge.observe(4, 0.0, UPRIGHT)
        judge.observe(5, 0.0, np.array([1.0, 1.0, 10.001]))
        judge.observe(6, 0.0, UPRIGHT)
        judge.observe(7, 0.0, UPRIGHT)
        self.assertIsNone(judge.passed_step)
        judge.observe(8, 0.8, np.array([0.0, -10.0, 10.0]))
        self.assertEqual(judge.passed_step, 8)
        self.assertEqual(judge.acquired_step, 6)

    def test_late_acquisition_and_failed_state_not_eligible(self):
        judge = HoldJudge(acquire_steps=1, hold_intervals=2, angle_limit_deg=10, cart_limit_m=0.8)
        judge.observe(0, 0.0, UPRIGHT, failed=True)
        judge.observe(1, 0.0, np.array([0.0, 0.0, float("nan")]))
        for step in range(2, 6):
            judge.observe(step, 0.0, UPRIGHT)
        self.assertIsNone(judge.passed_step)
        self.assertEqual(judge.best_intervals, 3)

    def test_missing_sample_restarts_hold(self):
        judge = HoldJudge(acquire_steps=10, hold_intervals=2, angle_limit_deg=10, cart_limit_m=0.8)
        judge.observe(0, 0.0, UPRIGHT)
        judge.observe(1, 0.0, UPRIGHT)
        judge.observe(3, 0.0, UPRIGHT)
        self.assertIsNone(judge.passed_step)

    def test_absolute_angle_accounts_for_preceding_hinges_and_wrap(self):
        q = [0.0, 2 * np.pi + 0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 0.0]
        np.testing.assert_allclose(true_angles_deg(np.array(q)), np.rad2deg([0.1, -0.1, 0.2]))

    def test_perturbation_settings_are_isolated(self):
        self.assertEqual(SCENARIOS["friction"].action_delay_steps, 0)
        self.assertFalse(any(SCENARIOS["friction"].observation_noise_std))
        self.assertEqual(SCENARIOS["latency"].hinge_friction_scale, 1.0)
        self.assertFalse(any(SCENARIOS["latency"].observation_noise_std))
        self.assertEqual(SCENARIOS["noise"].cart_friction_scale, 1.0)
        self.assertEqual(SCENARIOS["noise"].action_delay_steps, 0)
        self.assertEqual(SCENARIOS["combined"].action_delay_steps, 2)
        self.assertEqual(SCENARIOS["combined"].hinge_friction_scale, 1.5)
        self.assertTrue(all(SCENARIOS["combined"].observation_noise_std))

    def test_zero_controller_fails_hanging_rest_and_writes_valid_exports(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            for label in ("one", "two"):
                out = Path(directory) / label
                rc = main(["--controller", "zero", "--scenario", "combined", "--variants", "1",
                           "--acquire-seconds", ".04", "--hold-seconds", ".03", "--output-dir", str(out)])
                self.assertEqual(rc, 0)
            first, second = Path(directory) / "one", Path(directory) / "two"
            for name in ("summary.json", "episodes.csv", "trajectory.csv.gz"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            report = json.loads((first / "summary.json").read_text())["scenarios"]["combined"]
            self.assertEqual(report["exact_hanging_rest"]["result"], "acquisition_deadline")
            self.assertEqual(report["seeded_hanging_rest"]["successes"], 0)
            self.assertEqual(report["seeded_hanging_rest"]["trials"], 1)
            self.assertEqual(report["action_delay_s"], .02)
            self.assertAlmostEqual(report["actual_dof_damping"][0], .105)
            with gzip.open(first / "trajectory.csv.gz", "rt", newline="") as stream:
                zero = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(zero["true_q1_rad"]), np.pi)
            self.assertEqual(float(zero["true_dq1_rad_s"]), 0.0)
            self.assertNotEqual(zero["true_q1_rad"], zero["measured_q1_rad"])

    def test_internal_hold_strictly_exceeds_environment_threshold(self):
        env = TriplePendulumSwingupEnv(hold_seconds=0.02, max_steps=4)
        self.addCleanup(env.close)
        env.reset(seed=1, options={"qpos": [0, 0, 0, 0], "qvel": [0, 0, 0, 0]})
        action = np.zeros(1, dtype=np.float32)
        self.assertFalse(env.step(action)[4]["success"])
        self.assertFalse(env.step(action)[4]["success"])
        self.assertTrue(env.step(action)[4]["success"])

    def test_command_latency_changes_force_not_command(self):
        env = TriplePendulumSwingupEnv(action_delay_steps=2)
        self.addCleanup(env.close)
        env.reset(seed=1)
        commands = [0.25, -1, 0.4, 0.9]
        applied = []
        for command in commands:
            info = env.step(np.array([command], dtype=np.float32))[4]
            self.assertAlmostEqual(info["commanded_action"], command)
            applied.append(info["force"])
        self.assertEqual(applied, [0, 0, 5, -20])

    def test_terminal_ppo_rejects_residual_metadata_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "checkpoint.zip"
            p.touch()
            p.with_suffix(".train.json").write_text('{"policy_mode":"residual"}')
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
                main(["--controller", "tracker", "--checkpoint", str(p), "--terminal-ppo", str(p)])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("not LQR residual", stderr.getvalue())
