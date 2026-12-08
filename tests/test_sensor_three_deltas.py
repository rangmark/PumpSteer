"""Tests for PumpSteerSensor with 3-Delta control architecture."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ha_test_stubs  # noqa: F401

import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, AsyncMock

from custom_components.pumpsteer.sensor import PumpSteerSensor
from custom_components.pumpsteer.price_delta import PriceSlot


class TestSensorThreeDeltas(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.hass = MagicMock()
        self.config_entry = MagicMock()
        self.config_entry.entry_id = "test_entry"
        self.config_entry.data = {}
        self.config_entry.options = {}
        self.sensor = PumpSteerSensor(self.hass, self.config_entry)
        self.sensor._set_state = AsyncMock()

    async def test_update_three_deltas_boost(self):
        now = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
        # Mock price plan for today + tomorrow
        self.sensor._price_plan = [
            {"start": (now + timedelta(hours=i)).isoformat(), "price": 1.5 if i < 6 else 3.5}
            for i in range(24)
        ]
        self.sensor._current_price = 1.5

        await self.sensor._update_three_deltas(
            indoor=19.8,
            target=20.0,
            outdoor=5.0,
            current_cat="cheap",
            aggressiveness=3,
            comfort_floor=18.5,
            forecast_temps=[5.0] * 12,
            now=now,
            cfg={},
            holiday=False,
        )

        self.sensor._set_state.assert_called_once()
        fake_temp, mode, attrs, called_now = self.sensor._set_state.call_args[0]

        # In cheap hours, delta_price > 0 (boost)
        self.assertGreater(attrs["delta_price_c"], 0.5)
        # Total demand > 0 means fake_temp is colder than outdoor (5.0)
        self.assertLess(fake_temp, 5.0)
        self.assertEqual(mode, "preheating")
        self.assertEqual(attrs["pi_mode"], "deadband_quiet")
        # In user's HA template: (outdoor - fake_temp) > 0 -> lower vp_indoor -> heat pump heats!
        user_template_delta = round(5.0 - fake_temp, 1)
        self.assertGreater(user_template_delta, 0.5)

    async def test_update_three_deltas_brake(self):
        now = datetime(2026, 11, 16, 17, 0, tzinfo=timezone.utc)
        # Mock price plan
        self.sensor._price_plan = [
            {"start": (now + timedelta(hours=i)).isoformat(), "price": 4.0 if i < 6 else 1.5}
            for i in range(24)
        ]
        self.sensor._current_price = 4.0

        await self.sensor._update_three_deltas(
            indoor=19.8,
            target=20.0,
            outdoor=5.0,
            current_cat="expensive",
            aggressiveness=3,
            comfort_floor=18.5,
            forecast_temps=[5.0] * 12,
            now=now,
            cfg={},
            holiday=False,
        )

        self.sensor._set_state.assert_called_once()
        fake_temp, mode, attrs, called_now = self.sensor._set_state.call_args[0]

        # In expensive hours, delta_price < 0 (brake)
        self.assertLess(attrs["delta_price_c"], -0.5)
        # Total demand < 0 means fake_temp is warmer than outdoor (5.0)
        self.assertGreater(fake_temp, 5.0)
        self.assertEqual(mode, "braking")
        self.assertEqual(attrs["pi_mode"], "deadband_quiet")

    async def test_savings_thresholds_disable_and_max_out_price_delta(self):
        now = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
        # sigma = (2.5 - 2.0) / 2.5 = 20%
        self.sensor._price_plan = [
            {"start": (now + timedelta(hours=i)).isoformat(), "price": 2.0 if i < 6 else 2.5}
            for i in range(24)
        ]
        self.sensor._current_price = 2.0

        # Case 1: min_savings_threshold = 25% -> 20% is below threshold -> delta_price = 0.0
        await self.sensor._update_three_deltas(
            indoor=19.8,
            target=20.0,
            outdoor=5.0,
            current_cat="cheap",
            aggressiveness=5,
            comfort_floor=17.0,
            forecast_temps=[5.0] * 12,
            now=now,
            cfg={"min_savings_threshold": 25.0, "max_savings_threshold": 50.0},
            holiday=False,
        )
        _, _, attrs_off, _ = self.sensor._set_state.call_args[0]
        self.assertEqual(attrs_off["delta_price_c"], 0.0)
        self.assertEqual(attrs_off["savings_scale_pct"], 0.0)
        self.assertEqual(attrs_off["min_savings_threshold_pct"], 25.0)

        # Case 2: max_savings_threshold = 20% -> 20% hits 100% scale of aggressiveness=5!
        self.sensor._set_state.reset_mock()
        await self.sensor._update_three_deltas(
            indoor=19.8,
            target=20.0,
            outdoor=5.0,
            current_cat="cheap",
            aggressiveness=5,
            comfort_floor=17.0,
            forecast_temps=[5.0] * 12,
            now=now,
            cfg={"min_savings_threshold": 10.0, "max_savings_threshold": 20.0},
            holiday=False,
        )
        _, _, attrs_full, _ = self.sensor._set_state.call_args[0]
        self.assertAlmostEqual(attrs_full["savings_scale_pct"], 100.0)
        # aggressiveness=5 -> max_price_delta_c = (5/3)*2.0 = 3.33
        self.assertAlmostEqual(attrs_full["max_price_delta_c"], 3.33, places=2)
        self.assertAlmostEqual(attrs_full["effective_max_price_delta_c"], 3.33, places=2)
        self.assertGreater(attrs_full["delta_price_c"], 2.0)


if __name__ == "__main__":
    unittest.main()

