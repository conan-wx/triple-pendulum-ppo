"""Tests for simulation baselines and normalized residual composition."""
from __future__ import annotations

import unittest

import numpy as np

from pendulum.control import LQRController, residual_action
from pendulum.env import TriplePendulumEnv


class ControlTests(unittest.TestCase):
    def test_lqr_is_locally_stable_and_preserves_simulation_state(self):
        env = TriplePendulumEnv()
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=77)
        qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
        control = LQRController.from_env(env)
        self.assertLess(control.spectral_radius, 1.0)
        np.testing.assert_array_equal(env.data.qpos, qpos)
        np.testing.assert_array_equal(env.data.qvel, qvel)
        self.assertEqual(env.data.time, 0)
        np.testing.assert_array_equal(control(np.zeros(8)), np.zeros(1))
        self.assertTrue(env.action_space.contains(control(observation)))

    def test_residual_composes_normalized_commands_with_bounded_gain(self):
        positive = residual_action([0.2], [0.8], 0.25)
        np.testing.assert_allclose(positive, [0.4])
        np.testing.assert_array_equal(residual_action([0.95], [0.8], 0.25), [1])
        np.testing.assert_array_equal(residual_action([-0.95], [-0.8], 0.25), [-1])
        np.testing.assert_allclose(residual_action([0.2], [-1], 0), [0.2])
        with self.assertRaises(ValueError):
            residual_action([0.2], [1], 1.1)
