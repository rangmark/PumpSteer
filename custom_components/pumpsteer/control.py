"""
PumpSteer control module.

Contains:
  - PIResult / PIController  — discrete-time PI controller used by sensor.py

Note: PumpSteerConfigFlow lives in config_flow.py (the standard HA location).
The duplicate class that was previously in this file has been removed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

_LOGGER = logging.getLogger(__name__)


# ── PI Controller ─────────────────────────────────────────────────────────────


@dataclass
class PIResult:
    """Result from one PI controller compute step."""

    offset: float
    p_term: float
    i_term: float
    error: float
    mode: str = "normal"


class DeadbandPIController:
    """
    Slow indoor PI controller with comfort deadband.

    Within [comfort_floor, comfort_ceiling]:
      - P-term is completely disabled (p_term = 0.0) so the controller does
        not react to or fight the 24h price-driven temperature swings.
      - I-term uses a very slow gain (ki_slow) to correct only long-term seasonal
        drift and wood stove / solar residual heat over multi-day periods.

    Outside the deadband:
      - Aggressive proportional and integral action kicks in to rescue comfort
        if the temperature drops below comfort_floor or rises above comfort_ceiling.
    """

    def __init__(
        self,
        kp_rescue: float = 3.0,
        ki_slow: float = 0.002,
        ki_rescue: float = 0.02,
        integral_clamp: float = 6.0,
        output_clamp: float = 12.0,
    ) -> None:
        self.kp_rescue: float = kp_rescue
        self.ki_slow: float = ki_slow
        self.ki_rescue: float = ki_rescue
        self.integral_clamp: float = integral_clamp
        self.output_clamp: float = output_clamp

        self._integral: float = 0.0
        self._last_time: Optional[datetime] = None

    def reset(self, now: Optional[datetime] = None) -> None:
        """Reset integrator state."""
        self._integral = 0.0
        self._last_time = now
        _LOGGER.debug("DeadbandPIController reset")

    def compute(
        self,
        indoor_temp: float,
        target_temp: float,
        comfort_floor: float,
        comfort_ceiling: float,
        now: datetime,
    ) -> PIResult:
        if self._last_time is None:
            dt_minutes = 1.0
        else:
            dt_seconds = (now - self._last_time).total_seconds()
            dt_minutes = max(0.01, min(dt_seconds / 60.0, 120.0))
        self._last_time = now

        if indoor_temp < comfort_floor:
            # Below comfort floor: aggressive heat rescue
            error = comfort_floor - indoor_temp
            p_term = self.kp_rescue * error
            self._integral += self.ki_rescue * error * dt_minutes
            mode = "rescue_cold"
        elif indoor_temp > comfort_ceiling:
            # Above comfort ceiling (e.g. wood stove or solar heat): aggressive curtailment
            error = comfort_ceiling - indoor_temp
            p_term = self.kp_rescue * error
            self._integral += self.ki_rescue * error * dt_minutes
            mode = "curtail_hot"
        else:
            # Inside comfort deadband: P is zero to let price delta steer freely
            p_term = 0.0
            error = target_temp - indoor_temp
            self._integral += self.ki_slow * error * dt_minutes
            mode = "deadband_quiet"

        self._integral = max(-self.integral_clamp, min(self.integral_clamp, self._integral))
        raw_output = p_term + self._integral
        clamped_output = max(-self.output_clamp, min(self.output_clamp, raw_output))

        _LOGGER.debug(
            "DeadbandPI: indoor=%.2f (floor=%.1f, ceil=%.1f) mode=%s error=%.2f P=%.2f I=%.2f -> delta=%.2f",
            indoor_temp,
            comfort_floor,
            comfort_ceiling,
            mode,
            error,
            p_term,
            self._integral,
            clamped_output,
        )

        return PIResult(
            offset=clamped_output,
            p_term=p_term,
            i_term=self._integral,
            error=error,
            mode=mode,
        )


class PIController:
    """
    Discrete-time PI controller for PumpSteer.
    offset < 0 → heat more (sensor.py negates to get positive demand).
    Anti-windup via integral clamp.
    brake_behavior='freeze' keeps integral constant while braking.
    brake_behavior='decay' slowly reduces it.
    """

    def __init__(self) -> None:
        self._integral: float = 0.0
        self._last_time: Optional[datetime] = None
        self._last_error: float = 0.0

    def reset(self, now: datetime) -> None:
        """Reset controller state (on mode switch or safe mode entry)."""
        self._integral = 0.0
        self._last_time = now
        self._last_error = 0.0
        _LOGGER.debug("PIController reset")

    def restart_clock(self, now: datetime) -> None:
        """Keep the integral but restart the time base.

        Used while inputs are briefly unavailable: the paused interval must not
        be integrated in one large step when control resumes.
        """
        self._last_time = now

    def compute(
        self,
        target_temp: float,
        indoor_temp: float,
        outdoor_temp: float,
        aggressiveness: float,
        update_time: datetime,
        braking_active: bool = False,
        kp: float = 8.0,
        ki: float = 0.05,
        kd: float = 0.0,
        feedforward_bias: float = 0.0,
        integral_clamp: float = 10.0,
        output_clamp: float = 20.0,
        min_fake_temp: float = -25.0,
        max_fake_temp: float = 25.0,
        brake_behavior: str = "freeze",
        decay_per_minute_on_brake: float = 0.98,
    ) -> PIResult:
        if self._last_time is None:
            dt_minutes = 1.0
        else:
            dt_seconds = (update_time - self._last_time).total_seconds()
            dt_minutes = max(dt_seconds / 60.0, 0.01)
        self._last_time = update_time

        error = target_temp - indoor_temp
        p_term = kp * error

        if braking_active:
            if brake_behavior == "decay":
                self._integral *= decay_per_minute_on_brake**dt_minutes
        else:
            self._integral += ki * error * dt_minutes
            self._integral = max(-integral_clamp, min(integral_clamp, self._integral))
        i_term = self._integral

        d_term = 0.0
        if kd > 0 and dt_minutes > 0:
            d_term = kd * (error - self._last_error) / dt_minutes
        self._last_error = error

        raw_output = -(p_term + i_term + d_term + feedforward_bias)
        clamped = max(-output_clamp, min(output_clamp, raw_output))

        _LOGGER.debug(
            "PI: error=%.2f P=%.2f I=%.2f → offset=%.2f (dt=%.1f min, braking=%s)",
            error,
            p_term,
            i_term,
            clamped,
            dt_minutes,
            braking_active,
        )
        return PIResult(offset=clamped, p_term=p_term, i_term=i_term, error=error)
