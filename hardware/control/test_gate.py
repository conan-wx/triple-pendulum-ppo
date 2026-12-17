import json
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from hardware.control.gate import CommandGate, Interlocks, Limits, Snapshot, State


# Synthetic limits for software tests only, not rig settings.
LIMITS = Limits(
    abs_observation=(0.25, 0.5, 0.5, 0.5, 1., 4., 4., 4.),
    max_link_tilt_rad=0.75, max_link_tilt_rate_rad_s=6.,
    abs_action_max=0.25, slew_per_s=2., max_sample_age_s=0.0625,
    max_tick_gap_s=0.125, max_sensor_skew_s=0.015625,
)
OK = Interlocks(True, True, True, True)
CENTER = (0.,) * 8


class CommandGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = CommandGate(LIMITS)
        self.start = Snapshot(10, 1., 0.0, CENTER)
        self.fresh = Snapshot(11, 1.03125, 0.0, CENTER)

    def arm(self):
        return self.gate.arm(1., self.start, OK, manual_request=True)

    def tick(self, *args):
        return self.gate.tick(*(args or (1.03125, self.fresh, OK, 1.0)))

    def assert_disabled(self, decision, state):
        self.assertIs(decision.state, state)
        self.assertIs(decision.drive_enable, False)
        self.assertEqual(decision.action, 0.0)

    def fault_case(self, reason, *, now=1.03125, sample=None, interlocks=OK, action=0.1):
        self.gate = CommandGate(LIMITS)
        self.arm()
        self.assert_disabled(
            result := self.tick(now, sample or self.fresh, interlocks, action), State.FAULTED,
        )
        self.assertEqual(result.reason, reason)
        self.assert_disabled(self.tick(), State.FAULTED)

    def test_no_output_at_startup_or_on_arm(self):
        self.assert_disabled(self.tick(), State.DISARMED)
        self.assert_disabled(
            self.gate.arm(1., self.start, OK, manual_request=1), State.DISARMED,
        )
        self.assert_disabled(self.arm(), State.ARMED)
        self.assertTrue(self.tick().drive_enable)
        self.assert_disabled(self.gate.decision, State.ARMED)

    def test_slew_limits_both_directions_and_amplitude(self):
        self.arm()
        expected = [0.0625, 0.125, 0.1875, 0.25, 0.25, 0.1875, 0.125, 0.0625,
                    0., -0.0625, -0.125, -0.1875, -0.25, -0.25]
        for index, value in enumerate(expected, start=1):
            t = 1. + index / 32.
            sample = Snapshot(10 + index, t, 0., CENTER)
            result = self.tick(t, sample, OK, 1. if index <= 5 else -1.)
            self.assertTrue(result.drive_enable)
            self.assertEqual(result.action, value)

    def test_interlocks_each_fail_closed(self):
        for name in asdict(OK):
            with self.subTest(name=name):
                self.fault_case(f"interlock:{name}", interlocks=replace(OK, **{name: False}))
        self.fault_case("interlock:guard_closed", interlocks=replace(OK, guard_closed=1))

    def test_bounds_in_all_eight_channels(self):
        from hardware.control.gate import OBSERVATION_FIELDS
        for index, name in enumerate(OBSERVATION_FIELDS):
            with self.subTest(name=name):
                vector = list(CENTER)
                vector[index] = -LIMITS.abs_observation[index]
                self.fault_case(
                    f"observation_limit:{name}", sample=replace(self.fresh, observation=vector),
                )

    def test_absolute_tilt_and_rate_limit_even_when_each_joint_is_in_range(self):
        for reason, vector in (
            ("absolute_link_tilt_limit:3", (0., 0.3, 0.3, 0.3, 0., 0., 0., 0.)),
            ("absolute_link_tilt_rate_limit:3", (0., 0., 0., 0., 0., -2.5, -2.5, -2.5)),
        ):
            with self.subTest(reason=reason):
                self.fault_case(reason, sample=replace(self.fresh, observation=vector))

    def test_invalid_observation(self):
        self.fault_case("invalid_observation_shape", sample=replace(self.fresh, observation=()))
        self.fault_case(
            "nonfinite:q1_rad", sample=replace(
                self.fresh, observation=[0., float("nan"), 0., 0., 0., 0., 0., 0.],
            ),
        )

    def test_bad_clock_and_sequence(self):
        self.fault_case("invalid_clock", now=float("inf"))
        self.fault_case("invalid_sample_clock", sample=replace(self.fresh, time_s=1.0625))
        self.fault_case("nonmonotonic_clock", sample=replace(self.fresh, time_s=1.))
        self.fault_case("nonmonotonic_clock", now=1., sample=replace(self.fresh, time_s=1.))
        self.fault_case("invalid_sequence", sample=replace(self.fresh, sequence=True))
        self.fault_case("sequence_discontinuity", sample=replace(self.fresh, sequence=10))
        self.fault_case("sequence_discontinuity", sample=replace(self.fresh, sequence=12))

    def test_stale_sample_timeout_and_skew(self):
        self.fault_case("stale_sample", now=1.125)
        self.fault_case("tick_timeout", now=1.25, sample=replace(self.fresh, time_s=1.25))
        self.fault_case(
            "invalid_or_excess_sensor_skew",
            now=1.0625, sample=replace(self.fresh, sensor_skew_s=0.03125),
        )
        self.fault_case(
            "invalid_or_excess_sensor_skew", sample=replace(self.fresh, sensor_skew_s=0.015625),
        )
        self.gate = CommandGate(LIMITS)
        self.arm()
        self.assertTrue(self.tick(
            1.0625, replace(self.fresh, sensor_skew_s=0.015625), OK, 0.0,
        ).drive_enable)

    def test_bad_action(self):
        for bad in (-1.01, 1.01, float("nan"), float("inf"), True, "0"):
            with self.subTest(action=bad):
                self.fault_case("invalid_normalized_action", action=bad)

    def test_fault_latches_until_manual_reset_followed_by_separate_arm(self):
        self.fault_case("interlock:estop_released", interlocks=replace(OK, estop_released=False))
        self.assert_disabled(self.arm(), State.FAULTED)
        self.assert_disabled(self.gate.disarm(), State.FAULTED)
        self.assert_disabled(self.gate.reset(manual_ack=False, drive_disabled=True), State.FAULTED)
        self.assert_disabled(self.gate.reset(manual_ack=True, drive_disabled=False), State.FAULTED)
        self.assert_disabled(self.gate.reset(manual_ack=True, drive_disabled=True), State.DISARMED)
        self.assert_disabled(self.tick(), State.DISARMED)
        self.assert_disabled(self.arm(), State.ARMED)
        self.assertTrue(self.tick().drive_enable)

    def test_explicit_disarm_removes_output_and_repeated_arm_trips(self):
        self.arm()
        self.assertTrue(self.tick().drive_enable)
        self.assert_disabled(self.gate.disarm(), State.DISARMED)
        self.assert_disabled(self.tick(), State.DISARMED)
        self.arm()
        self.assert_disabled(self.arm(), State.FAULTED)

    def test_bad_configuration(self):
        for overrides in (
            {"abs_observation": (0.5,) * 7}, {"abs_action_max": 1.5},
            {"max_sensor_skew_s": 0.125}, {"slew_per_s": 0.0},
            {"max_tick_gap_s": float("inf")},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(LIMITS, **overrides)


class ReplayCLITests(unittest.TestCase):
    def test_cli_end_to_end(self):
        result = subprocess.run(
            [sys.executable, "-m", "hardware.control.replay",
             "hardware/control/example_limits.json", "hardware/control/example_events.jsonl"],
            capture_output=True, text=True, check=True,
        )
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row["drive_enable"] for row in rows], [False, True, False, False])
        self.assertEqual(rows[-2]["reason"], "interlock:estop_released")
        self.assertEqual(rows[-1]["state"], "faulted")

    def test_cli_stops_at_malformed_row(self):
        source = Path("hardware/control/example_events.jsonl").read_text(encoding="utf-8")
        bad = source.splitlines()[:2] + ['{"event":"tick"}'] + source.splitlines()[2:]
        result = subprocess.run(
            [sys.executable, "-m", "hardware.control.replay",
             "hardware/control/example_limits.json", "-"],
            input="\n".join(bad), capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["reason"], "malformed_replay_event")
        self.assertIs(rows[-1]["drive_enable"], False)


if __name__ == "__main__":
    unittest.main()
