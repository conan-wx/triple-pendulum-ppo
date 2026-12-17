"""Known-delay compensation tests independent of the optimized checkpoint."""

import unittest

import numpy as np

from pendulum.swingup_delay import DelayCompensatedSwingUp


class _Tracker:
    def reset(self):
        self.step_count = 0
        self.trace = []

    def __call__(self, obs):
        self.trace.append((self.step_count, obs))
        self.step_count += 1
        return np.array([0.1 * self.step_count], dtype=np.float32)


class DelayTests(unittest.TestCase):
    def test_zero_delay_is_exact_passthrough(self):
        raw_tracker = _Tracker()
        raw_tracker.reset()
        wrapped_tracker = _Tracker()
        predictor_calls = []
        wrapped = DelayCompensatedSwingUp(wrapped_tracker, predictor_calls.append, 0)
        for k in range(3):
            obs = np.full(8, k / 3, dtype=np.float32)
            reference = raw_tracker(obs)
            actual = wrapped(obs)
            self.assertIs(wrapped_tracker.trace[-1][1], obs)
            self.assertEqual(actual.dtype, reference.dtype)
            np.testing.assert_array_equal(actual, reference)
            self.assertEqual(wrapped_tracker.step_count, raw_tracker.step_count)
        self.assertFalse(predictor_calls)

    def test_predicts_in_fifo_order_and_shifts_reference_time(self):
        logged_pending = []

        def step(state, pending):
            logged_pending.append(pending)
            return state + pending

        tracker = _Tracker()
        wrapped = DelayCompensatedSwingUp(tracker, step, 2)
        obs = np.zeros(8)
        cmd1 = wrapped(obs)
        cmd2 = wrapped(obs)
        wrapped(obs)
        np.testing.assert_allclose(logged_pending, [0.0, 0.0, 0.0, cmd1[0], cmd1[0], cmd2[0]])
        self.assertEqual([step_id for step_id, _ in tracker.trace], [2, 3, 4])
        np.testing.assert_allclose(tracker.trace[-1][1], cmd1[0] + cmd2[0], atol=1e-7)
        np.testing.assert_array_equal(obs, 0.0)
        wrapped.reset()
        wrapped(obs)
        np.testing.assert_array_equal(logged_pending[-2:], 0.0)
        self.assertEqual(tracker.trace[-1][0], 2)

    def test_rejects_invalid_delay_and_measurement(self):
        for bad in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                DelayCompensatedSwingUp(_Tracker(), lambda x, _: x, bad)
        with self.assertRaises(ValueError):
            DelayCompensatedSwingUp(_Tracker(), None, 2)
        controller = DelayCompensatedSwingUp(_Tracker(), lambda x, _: x, 1)
        with self.assertRaises(ValueError):
            controller(np.full(8, np.nan))
