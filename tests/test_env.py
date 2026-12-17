"""Contract tests for the balance-only simulator (do not require graphics)."""
from __future__ import annotations

import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from pendulum.env import TriplePendulumEnv


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = TriplePendulumEnv()
        self.addCleanup(self.env.close)
        self.zero = np.array([0.0], dtype=np.float32)

    def test_gymnasium_contract(self):
        check_env(self.env, skip_render_check=True)

    def test_reset_is_seeded_and_near_upright(self):
        observation, info = self.env.reset(seed=42)
        repeated, repeated_info = self.env.reset(seed=42)
        different, _ = self.env.reset(seed=43)
        self.assertEqual(observation.shape, (8,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertTrue(self.env.observation_space.contains(observation))
        np.testing.assert_array_equal(observation, repeated)
        self.assertFalse(np.array_equal(observation, different))
        np.testing.assert_array_equal(info["abs_angles"], repeated_info["abs_angles"])
        self.assertTrue(np.all(np.abs(info["abs_angles"]) <= 0.015 + 1e-12))
        self.assertEqual(info["elapsed_steps"], 0)
        self.assertEqual(info["sim_time"], 0)
        self.assertIsNone(info["failure_reason"])

    def test_fixed_reset_can_report_absolute_angles_separately(self):
        qpos = [0.05, 0.20, -0.30, 0.15]
        qvel = [0.02, 0.30, -0.50, 0.10]
        obs, info = self.env.reset(seed=1, options={"qpos": qpos, "qvel": qvel})
        np.testing.assert_allclose(obs[:4], qpos, atol=1e-6)
        np.testing.assert_allclose(obs[4:], qvel, atol=1e-6)
        np.testing.assert_allclose(info["abs_angles"], [0.2, -0.1, 0.05], atol=1e-10)
        np.testing.assert_allclose(info["abs_angular_velocities"], [0.3, -0.2, -0.1], atol=1e-10)
        self.assertAlmostEqual(info["cart_position"], 0.05)
        self.assertAlmostEqual(info["cart_velocity"], 0.02)

    def test_same_seed_and_inputs_match_exactly(self):
        inputs = [0.25, -0.25, 0.125, 0.0, 0.05]

        def rollout():
            self.env.reset(seed=101)
            return [self.env.step(np.array([act], dtype=np.float32)) for act in inputs]

        first, second = rollout(), rollout()
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:4], b[1:4])
            np.testing.assert_array_equal(a[4]["abs_angles"], b[4]["abs_angles"])

    def test_action_scaling_time_and_force(self):
        self.env.reset(seed=123, options={"reset_scale": 0})
        _, reward, terminated, truncated, info = self.env.step(np.array([0.5], dtype=np.float32))
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated or truncated)
        self.assertAlmostEqual(self.env.dt, 0.01)
        self.assertAlmostEqual(info["sim_time"], self.env.dt)
        self.assertEqual(info["elapsed_steps"], 1)
        self.assertAlmostEqual(info["force"], self.env.max_force * 0.5)

    def test_time_limit_truncates_without_termination(self):
        env = TriplePendulumEnv(max_steps=2, reset_scale=0)
        self.addCleanup(env.close)
        env.reset(seed=1)
        _, _, terminated, truncated, _ = env.step(self.zero)
        self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = env.step(self.zero)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertIsNone(info["failure_reason"])

    def test_track_limit_is_termination_and_takes_priority_over_time_limit(self):
        env = TriplePendulumEnv(max_steps=1)
        self.addCleanup(env.close)
        env.reset(seed=1, options={"qpos": [env.cart_limit + 0.01, 0.0, 0.0, 0.0], "qvel": [0] * 4})
        _, _, terminated, truncated, info = env.step(self.zero)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure_reason"], "track_limit")

    def test_rod_failure_checks_absolute_not_relative_angle(self):
        relative = [0.25, 0.25, 0.25]
        self.assertLess(max(relative), self.env.angle_limit)
        self.assertGreater(sum(relative), self.env.angle_limit)
        self.env.reset(seed=1, options={"qpos": [0.0, *relative], "qvel": [0] * 4})
        _, _, terminated, truncated, info = self.env.step(self.zero)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure_reason"], "angle_limit")
