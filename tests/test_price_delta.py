"""Tests for PriceDeltaController."""

import sys
from pathlib import Path

# Add tests/ to path and load HA stubs
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ha_test_stubs  # noqa: F401

import unittest
from datetime import datetime, timezone, timedelta
from custom_components.pumpsteer.price_delta import (
    PriceDeltaController,
    PriceSlot,
)


class TestPriceDeltaController(unittest.TestCase):
    def setUp(self):
        self.controller = PriceDeltaController(max_delta_c=2.0)

    def test_zero_sum_degree_hours(self):
        # 24-hour synthetic profile with peaks and valleys
        base_time = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        prices = [
            1.5, 1.4, 1.3, 1.2, 1.3, 1.8,
            2.5, 3.0, 2.8, 2.7, 2.6, 2.5,
            2.4, 2.6, 2.8, 3.5, 4.0, 3.8,
            3.2, 2.9, 2.6, 2.2, 1.9, 1.6
        ]
        slots = [
            PriceSlot(start=base_time + timedelta(hours=i), price=p)
            for i, p in enumerate(prices)
        ]

        self.controller.update_schedule(slots, now=base_time)
        plan = self.controller.schedule_plan
        self.assertEqual(len(plan), 24)

        # Net degree-hours should be ~0 (within rounding of each slot to 2 decimals)
        net_dh = sum(s["delta_c"] for s in plan)
        self.assertAlmostEqual(net_dh, 0.0, delta=0.1)

        # Inverted logic: min price should give highest positive delta
        min_slot = min(plan, key=lambda s: s["price"])
        max_slot = max(plan, key=lambda s: s["price"])
        self.assertGreater(min_slot["delta_c"], 0)
        self.assertLess(max_slot["delta_c"], 0)
        self.assertEqual(min_slot["delta_c"], max(s["delta_c"] for s in plan))
        self.assertEqual(max_slot["delta_c"], min(s["delta_c"] for s in plan))

    def test_flat_prices(self):
        base_time = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        slots = [
            PriceSlot(start=base_time + timedelta(hours=i), price=2.0)
            for i in range(24)
        ]
        self.controller.update_schedule(slots, now=base_time)
        for s in self.controller.schedule_plan:
            self.assertEqual(s["delta_c"], 0.0)

    def test_get_delta_lookup(self):
        base_time = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        slots = [
            PriceSlot(start=base_time, price=1.0),
            PriceSlot(start=base_time + timedelta(hours=1), price=3.0),
        ]
        self.controller.update_schedule(slots, now=base_time)

        # At hour 0 (price=1.0, cheap -> boost)
        res0 = self.controller.get_delta(base_time + timedelta(minutes=15))
        self.assertGreater(res0.delta_c, 0.0)

        # At hour 1 (price=3.0, expensive -> brake)
        res1 = self.controller.get_delta(base_time + timedelta(hours=1, minutes=30))
        self.assertLess(res1.delta_c, 0.0)

    def test_with_real_dump_data(self):
        import csv
        csv_path = '/home/rangis/.gemini/antigravity/brain/e615a5f1-7db7-43e1-b4b7-6099e6ecac74/.user_uploaded/media_1795468359919_5fece0b5.csv'
        try:
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                slots = []
                for row in reader:
                    if row.get('entity_id') == 'sensor.nordpool_kwh_se3_sek_3_095_025':
                        try:
                            dt = datetime.fromisoformat(row['last_changed'])
                            val = float(row['state'])
                            slots.append(PriceSlot(start=dt, price=val))
                        except ValueError:
                            pass
        except FileNotFoundError:
            return

        self.assertGreater(len(slots), 100)
        # Test 35-hour planning window starting at 13:00 on Nov 16
        start_1300 = datetime(2026, 11, 16, 13, 0, tzinfo=timezone.utc)
        self.controller.update_schedule(slots, now=start_1300)
        plan = self.controller.schedule_plan
        self.assertGreaterEqual(len(plan), 30)

        # Net degree-hours should be ~0 (sum of rounded deltas)
        net_dh = sum(s["delta_c"] for s in plan)
        self.assertAlmostEqual(net_dh, 0.0, delta=0.5)

        # Night cheap valley on Nov 17 03:00 should be BOOST
        res_night = self.controller.get_delta(datetime(2026, 11, 17, 3, 30, tzinfo=timezone.utc))
        self.assertGreater(res_night.delta_c, 0.4)

        # Night cheapest valley on Nov 17 04:00 should be even stronger BOOST
        res_night_deep = self.controller.get_delta(datetime(2026, 11, 17, 4, 30, tzinfo=timezone.utc))
        self.assertGreater(res_night_deep.delta_c, 0.5)

        # Peak at 17:00 on Nov 17 should be BRAKE
        res_peak = self.controller.get_delta(datetime(2026, 11, 17, 17, 15, tzinfo=timezone.utc))
        self.assertLess(res_peak.delta_c, -0.4)

    def test_negative_prices_clamped_to_100_percent(self):
        # Negative prices e.g. -0.50 to +1.00 SEK: spread = 1.50, sigma unconstrained = 1.50
        # Clamped sigma must be 1.0
        base_time = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        slots = [
            PriceSlot(start=base_time, price=-0.50),
            PriceSlot(start=base_time + timedelta(hours=1), price=1.00),
        ]
        self.controller.update_schedule(slots, now=base_time)
        res = self.controller.get_delta(base_time)
        self.assertAlmostEqual(res.savings_potential, 1.0)
        # Max delta should not exceed max_delta_c (2.0)
        self.assertLessEqual(abs(res.delta_c), 2.0)

    def test_spread_gate_dampens_flat_days(self):
        # Very flat day: prices between 0.10 and 0.20 SEK (spread = 0.10 SEK, < 0.50 threshold)
        base_time = datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)
        slots = [
            PriceSlot(start=base_time, price=0.10),
            PriceSlot(start=base_time + timedelta(hours=1), price=0.20),
        ]
        self.controller.update_schedule(slots, now=base_time)
        res = self.controller.get_delta(base_time)
        # Without spread gate: sigma = 50%, delta = 1.0C.
        # With spread gate: spread_gate = 0.10 / 0.50 = 0.20, f_vol = 0.50 * 0.20 = 0.10 -> delta = 0.20C
        self.assertLessEqual(abs(res.delta_c), 0.25)


if __name__ == "__main__":
    unittest.main()
