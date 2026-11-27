"""Tests for ForecastDeltaController."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ha_test_stubs  # noqa: F401

import unittest
from custom_components.pumpsteer.forecast_delta import ForecastDeltaController


class TestForecastDeltaController(unittest.TestCase):
    def setUp(self):
        self.controller = ForecastDeltaController(gain=0.25, max_delta_c=1.5, lookahead_hours=12)

    def test_colder_trend_boosts(self):
        # Current outdoor is +5°C, forecast averages -3°C (drop of 8°C)
        res = self.controller.compute(
            current_outdoor=5.0,
            forecast_temps=[-3.0] * 12,
        )
        # trend = 5 - (-3) = 8. raw = 8 * 0.25 = 2.0 -> clamped to 1.5
        self.assertEqual(res.delta_c, 1.5)
        self.assertEqual(res.temp_trend_c, 8.0)

    def test_warmer_trend_preheats_less_or_precooled(self):
        # Current outdoor is 0°C, forecast averages +6°C (rise of 6°C)
        res = self.controller.compute(
            current_outdoor=0.0,
            forecast_temps=[6.0] * 12,
        )
        # trend = 0 - 6 = -6. raw = -6 * 0.25 = -1.5
        self.assertEqual(res.delta_c, -1.5)
        self.assertEqual(res.temp_trend_c, -6.0)

    def test_flat_forecast_is_neutral(self):
        res = self.controller.compute(
            current_outdoor=4.0,
            forecast_temps=[4.0] * 12,
        )
        self.assertEqual(res.delta_c, 0.0)


if __name__ == "__main__":
    unittest.main()

