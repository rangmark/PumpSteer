"""Integration tests for the 3-Delta control architecture."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ha_test_stubs  # noqa: F401

import unittest
from datetime import datetime, timezone, timedelta

from custom_components.pumpsteer.price_delta import PriceDeltaController, PriceSlot
from custom_components.pumpsteer.forecast_delta import ForecastDeltaController
from custom_components.pumpsteer.control import DeadbandPIController


class TestThreeDeltasIntegration(unittest.TestCase):
    def setUp(self):
        self.price_ctrl = PriceDeltaController(max_delta_c=2.0, max_horizon_hours=36)
        self.forecast_ctrl = ForecastDeltaController(gain=0.25, max_delta_c=1.5, lookahead_hours=12)
        self.pi_ctrl = DeadbandPIController(kp_rescue=3.0, ki_slow=0.002, ki_rescue=0.02)

    def compute_total_output(
        self,
        now: datetime,
        real_outdoor: float,
        indoor: float,
        target: float,
        comfort_floor: float,
        comfort_ceiling: float,
        forecast_temps: list,
    ) -> dict:
        # Delta 1: Price
        p_res = self.price_ctrl.get_delta(now)
        d_price = p_res.delta_c

        # Delta 2: Forecast
        f_res = self.forecast_ctrl.compute(real_outdoor, forecast_temps)
        d_forecast = f_res.delta_c

        # Delta 3: Deadband PI
        pi_res = self.pi_ctrl.compute(
            indoor_temp=indoor,
            target_temp=target,
            comfort_floor=comfort_floor,
            comfort_ceiling=comfort_ceiling,
            now=now,
        )
        d_pi = pi_res.offset

        # Combined Total Delta
        d_total = d_price + d_forecast + d_pi

        # Fake Outdoor output for PumpSteer
        fake_outdoor = round(real_outdoor - d_total, 1)

        # Delta that the user's template converts to vp_indoor
        user_template_delta = round(real_outdoor - fake_outdoor, 1)

        return {
            "d_price": d_price,
            "d_forecast": d_forecast,
            "d_pi": d_pi,
            "d_total": round(d_total, 2),
            "fake_outdoor": fake_outdoor,
            "user_template_delta": user_template_delta,
            "pi_mode": pi_res.mode,
        }

    def test_night_cheap_boost_inside_deadband(self):
        base_time = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
        # Setup 24h slots with cheap night and expensive afternoon
        slots = [
            PriceSlot(start=base_time + timedelta(hours=i), price=1.5 if i < 6 else (4.0 if 14 <= i <= 20 else 2.5))
            for i in range(24)
        ]
        self.price_ctrl.update_schedule(slots, now=base_time)

        # Night 02:00: cheap price, flat weather, indoor 19.8 (target 20, floor 19, ceiling 21.5)
        out = self.compute_total_output(
            now=base_time + timedelta(minutes=15),
            real_outdoor=4.0,
            indoor=19.8,
            target=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            forecast_temps=[4.0] * 12,
        )

        self.assertGreater(out["d_price"], 0.8)  # Strong price boost
        self.assertEqual(out["pi_mode"], "deadband_quiet")  # PI stays quiet!
        self.assertLess(out["fake_outdoor"], 4.0)  # fake_outdoor colder than real
        self.assertGreater(out["user_template_delta"], 0.8)  # user template calls for heat

    def test_afternoon_expensive_brake_inside_deadband(self):
        base_time = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
        slots = [
            PriceSlot(start=base_time + timedelta(hours=i), price=1.5 if i < 6 else (4.0 if 14 <= i <= 20 else 2.5))
            for i in range(24)
        ]
        self.price_ctrl.update_schedule(slots, now=base_time)

        # 16:00: peak price 4.0 SEK, indoor still comfortable at 19.5 (above floor 19.0)
        out = self.compute_total_output(
            now=base_time + timedelta(hours=14, minutes=30),
            real_outdoor=4.0,
            indoor=19.5,
            target=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            forecast_temps=[4.0] * 12,
        )

        self.assertLess(out["d_price"], -0.8)  # Strong price brake
        self.assertEqual(out["pi_mode"], "deadband_quiet")  # PI does NOT fight the brake!
        self.assertGreater(out["fake_outdoor"], 4.0)  # fake_outdoor warmer than real (braking)
        self.assertLess(out["user_template_delta"], -0.8)

    def test_wood_stove_override(self):
        # Indoor heats up to 22.8C due to wood stove (above ceiling 21.5)
        base_time = datetime(2026, 11, 16, 2, 0, tzinfo=timezone.utc)
        slots = [PriceSlot(start=base_time, price=1.5)]
        self.price_ctrl.update_schedule(slots, now=base_time)

        out = self.compute_total_output(
            now=base_time + timedelta(minutes=15),
            real_outdoor=4.0,
            indoor=22.8,
            target=20.0,
            comfort_floor=19.0,
            comfort_ceiling=21.5,
            forecast_temps=[4.0] * 12,
        )

        self.assertEqual(out["pi_mode"], "curtail_hot")
        # PI aggressively cuts demand (negative offset)
        self.assertLess(out["d_pi"], -3.0)
        # Total output is heavily braked, preventing house from overheating further
        self.assertGreater(out["fake_outdoor"], 6.0)


if __name__ == "__main__":
    unittest.main()

