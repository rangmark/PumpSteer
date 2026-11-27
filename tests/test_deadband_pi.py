"""Tests for DeadbandPIController."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ha_test_stubs  # noqa: F401

import unittest
from datetime import datetime, timezone, timedelta
from custom_components.pumpsteer.control import DeadbandPIController


class TestDeadbandPIController(unittest.TestCase):
    def setUp(self):
        self.pi = DeadbandPIController(
            kp_rescue=3.0,
            ki_slow=0.002,
            ki_rescue=0.02,
        )

    def test_inside_deadband(self):
        # Target = 20.0, Floor = 19.0, Ceiling = 21.5
        # Indoor = 19.8 (inside deadband)
        now = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        res = self.pi.compute(
            indoor_temp=19.8,
            target_temp=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            now=now,
        )
        self.assertEqual(res.mode, "deadband_quiet")
        self.assertEqual(res.p_term, 0.0)  # P must be 0 inside deadband!
        self.assertAlmostEqual(res.offset, 0.0, delta=0.1)

    def test_below_comfort_floor_rescues(self):
        # Indoor drops to 18.5 (0.5 below floor 19.0)
        now = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        self.pi.reset(now)
        res = self.pi.compute(
            indoor_temp=18.5,
            target_temp=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            now=now + timedelta(minutes=5),
        )
        self.assertEqual(res.mode, "rescue_cold")
        # P = 3.0 * (19.0 - 18.5) = 1.5
        self.assertGreaterEqual(res.p_term, 1.5)
        self.assertGreater(res.offset, 1.5)

    def test_above_comfort_ceiling_curtails(self):
        # Indoor rises to 22.5 (e.g. wood stove, 1.0 above ceiling 21.5)
        now = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
        self.pi.reset(now)
        res = self.pi.compute(
            indoor_temp=22.5,
            target_temp=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            now=now + timedelta(minutes=5),
        )
        self.assertEqual(res.mode, "curtail_hot")
        # P = 3.0 * (21.5 - 22.5) = -3.0
        self.assertLessEqual(res.p_term, -3.0)
        self.assertLess(res.offset, -3.0)


if __name__ == "__main__":
    unittest.main()

