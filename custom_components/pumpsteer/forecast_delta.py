"""
Forecast Delta Controller for PumpSteer.

Calculates a temperature delta based on the weather forecast trend:
- If outdoor temperature is expected to DROP (getting colder):
    ΔT_forecast > 0 (boost heating beforehand so the house is charged).
- If outdoor temperature is expected to RISE (getting warmer):
    ΔT_forecast < 0 (precool / curtail heating to prevent overheating and save energy).
- If outdoor temperature is steady:
    ΔT_forecast == 0.0
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

_LOGGER = logging.getLogger(__name__)


@dataclass
class ForecastDeltaResult:
    """Result from the forecast delta calculation."""

    delta_c: float
    current_outdoor: float
    forecast_avg_outdoor: float
    temp_trend_c: float  # (current - forecast_avg)


class ForecastDeltaController:
    """Calculates preheat/precool temperature delta from outdoor forecast trends."""

    def __init__(
        self,
        gain: float = 0.25,
        max_delta_c: float = 1.5,
        lookahead_hours: int = 12,
    ) -> None:
        """
        :param gain: Offset °C per °C of predicted outdoor temperature change.
                     E.g. gain=0.25 means a 4°C outdoor drop gives a +1.0°C preheat boost.
        :param max_delta_c: Maximum temperature offset from weather trend (e.g. ±1.5°C).
        :param lookahead_hours: How many hours ahead to analyze the temperature trend.
        """
        self.gain: float = gain
        self.max_delta_c: float = max_delta_c
        self.lookahead_hours: int = lookahead_hours

    def compute(
        self,
        current_outdoor: float,
        forecast_temps: List[float],
    ) -> ForecastDeltaResult:
        if not forecast_temps:
            return ForecastDeltaResult(
                delta_c=0.0,
                current_outdoor=current_outdoor,
                forecast_avg_outdoor=current_outdoor,
                temp_trend_c=0.0,
            )

        window = forecast_temps[: self.lookahead_hours]
        if not window:
            return ForecastDeltaResult(
                delta_c=0.0,
                current_outdoor=current_outdoor,
                forecast_avg_outdoor=current_outdoor,
                temp_trend_c=0.0,
            )

        forecast_avg = sum(window) / len(window)
        # Getting colder (current > forecast) -> positive boost (preheat)
        # Getting warmer (current < forecast) -> negative offset (curtail/precool)
        trend = current_outdoor - forecast_avg
        raw_delta = trend * self.gain
        clamped_delta = max(-self.max_delta_c, min(self.max_delta_c, raw_delta))
        rounded_delta = round(clamped_delta, 2)

        _LOGGER.debug(
            "ForecastDelta: current=%.1f forecast_avg=%.1f (window=%dh) trend=%.1f -> delta=%.2f°C",
            current_outdoor,
            forecast_avg,
            len(window),
            trend,
            rounded_delta,
        )

        return ForecastDeltaResult(
            delta_c=rounded_delta,
            current_outdoor=current_outdoor,
            forecast_avg_outdoor=round(forecast_avg, 2),
            temp_trend_c=round(trend, 2),
        )

