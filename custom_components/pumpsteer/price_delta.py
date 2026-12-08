"""
Price Delta Controller for PumpSteer.

Calculates an inverted electricity price delta (ΔT_price) where:
- ΔT_price reaches its maximum boost when electricity price is at its minimum.
- ΔT_price reaches its maximum brake when electricity price is at its maximum.
- ΔT_price is exactly 0.0 when current price equals the horizon average price.
- Net degree-hours over the planning horizon are strictly zero:
    ∑ (ΔT_price * Δt) == 0
  This guarantees that thermal energy boosted during cheap hours equals
  thermal energy saved during expensive hours, preventing indoor drift.
- The schedule is calculated over the remaining hours of today + all hours of
  tomorrow (e.g. ~35 hours when day-ahead prices arrive at ~13:00) and held in
  memory until the next day-ahead release.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

_LOGGER = logging.getLogger(__name__)


@dataclass
class PriceSlot:
    """A price slot with start timestamp and price."""

    start: datetime
    price: float


@dataclass
class PriceDeltaResult:
    """Result for the current time step from the price delta controller."""

    delta_c: float
    current_price: float
    p_avg: float
    p_min: float
    p_max: float
    savings_potential: float  # sigma in [0, 1]
    horizon_hours: float
    net_horizon_degree_hours: float
    savings_scale: float = 0.0
    volatility_factor: float = 0.0
    effective_max_delta_c: float = 0.0


class PriceDeltaController:
    """Manages the inverted price curve and rolling planning horizon."""

    def __init__(
        self,
        max_delta_c: float = 2.0,
        max_horizon_hours: int = 36,
        spread_gate_threshold: float = 0.50,
        min_savings_threshold: float = 0.15,
        max_savings_threshold: float = 0.60,
    ) -> None:
        """
        Initialize the price delta controller.

        :param max_delta_c: Maximum temperature swing permitted by comfort (e.g. 2.0°C).
        :param max_horizon_hours: Maximum forward hours to plan for (default 36h: remaining today + tomorrow).
        :param spread_gate_threshold: Minimum price spread (SEK/kWh) for 100% full swing (dampens flat days).
        :param min_savings_threshold: Minimum savings potential (0.0-1.0) to activate price delta.
        :param max_savings_threshold: Savings potential (0.0-1.0) at which 100% of max_delta_c is used.
        """
        self.max_delta_c: float = max_delta_c
        self.max_horizon_hours: int = max_horizon_hours
        self.spread_gate_threshold: float = spread_gate_threshold
        self.min_savings_threshold: float = min_savings_threshold
        self.max_savings_threshold: float = max_savings_threshold
        self._slot_duration: timedelta = timedelta(hours=1)
        self._schedule: Dict[datetime, float] = {}
        self._schedule_slots: List[Dict[str, Any]] = []
        self._last_plan_time: Optional[datetime] = None
        self._last_horizon_key: Optional[str] = None
        self._stats: Dict[str, Any] = {
            "p_avg": 0.0,
            "p_min": 0.0,
            "p_max": 0.0,
            "savings_potential": 0.0,
            "savings_scale": 0.0,
            "spread_gate": 1.0,
            "volatility_factor": 0.0,
            "effective_max_delta_c": 0.0,
            "horizon_hours": 0.0,
            "net_degree_hours": 0.0,
        }

    def update_schedule(
        self,
        slots: List[PriceSlot],
        now: datetime,
        force_recalculate: bool = False,
    ) -> bool:
        """
        Update the inverted price schedule if new prices are available.

        Only rebuilds when the available price horizon changes (e.g. tomorrow's
        prices published around 13:00) or force_recalculate is True.
        Returns True if a new plan was computed, False otherwise.
        """
        if not slots:
            _LOGGER.debug("PriceDeltaController: no price slots provided")
            return False

        # Ensure sorted by start time
        sorted_slots = sorted(slots, key=lambda s: s.start)

        # Slot duration is inferred from the first two slots, defaulting to 1 hour
        slot_duration = timedelta(hours=1)
        if len(sorted_slots) >= 2:
            diff = sorted_slots[1].start - sorted_slots[0].start
            if timedelta(minutes=10) <= diff <= timedelta(hours=2):
                slot_duration = diff

        # Active horizon starts at the slot containing `now` and caps at max_horizon_hours
        max_horizon_end = now + timedelta(hours=self.max_horizon_hours)
        active_slots = [
            s for s in sorted_slots
            if (s.start + slot_duration > now) and (s.start <= max_horizon_end)
        ]
        if not active_slots:
            _LOGGER.debug("PriceDeltaController: no current or future slots found")
            return False

        horizon_key = (
            f"{active_slots[0].start.isoformat()}_{active_slots[-1].start.isoformat()}"
            f"_{len(active_slots)}_{self.max_delta_c:.3f}_{self.min_savings_threshold:.3f}"
            f"_{self.max_savings_threshold:.3f}_{self.spread_gate_threshold:.3f}"
        )
        if not force_recalculate and horizon_key == self._last_horizon_key:
            return False  # Active plan remains unchanged

        prices = [s.price for s in active_slots]
        p_avg = sum(prices) / len(prices)
        p_min = min(prices)
        p_max = max(prices)
        spread = p_max - p_min

        # Savings potential sigma: relative difference between max and min price, clamped to [0.0, 1.0]
        sigma = min(1.0, max(0.0, spread / p_max)) if p_max > 0 else 0.0

        # Calibrated savings activation scale:
        # 0.0 below min_savings_threshold, linear ramp to 1.0 at max_savings_threshold.
        min_s = max(0.0, min(1.0, self.min_savings_threshold))
        max_s = max(min_s, min(1.0, self.max_savings_threshold))
        if sigma <= 0.0 or sigma < min_s:
            savings_scale = 0.0
        elif max_s <= min_s or sigma >= max_s:
            savings_scale = 1.0
        else:
            savings_scale = (sigma - min_s) / (max_s - min_s)

        # Absolute spread gate: dampens swings on flat days where spread is under threshold
        spread_gate = (
            min(1.0, max(0.0, spread / self.spread_gate_threshold))
            if self.spread_gate_threshold > 0
            else 1.0
        )
        volatility_factor = savings_scale * spread_gate
        effective_max_delta = self.max_delta_c * volatility_factor

        # Maximum deviation from the mean across the horizon
        d_max = max(p_avg - p_min, p_max - p_avg)

        # Build schedule: delta_i = effective_max_delta * (p_avg - p_i) / d_max
        new_schedule: Dict[datetime, float] = {}
        schedule_list: List[Dict[str, Any]] = []

        for s in active_slots:
            if d_max > 1e-6 and effective_max_delta > 0:
                delta = effective_max_delta * (p_avg - s.price) / d_max
            else:
                delta = 0.0
            rounded_delta = round(delta, 2)
            new_schedule[s.start] = rounded_delta
            schedule_list.append(
                {
                    "start": s.start.isoformat(),
                    "price": round(s.price, 3),
                    "delta_c": rounded_delta,
                }
            )

        self._slot_duration = slot_duration
        self._schedule = new_schedule
        self._schedule_slots = schedule_list
        self._last_plan_time = now
        self._last_horizon_key = horizon_key

        net_dh = sum(new_schedule.values()) * (slot_duration.total_seconds() / 3600.0)
        self._stats = {
            "p_avg": round(p_avg, 3),
            "p_min": round(p_min, 3),
            "p_max": round(p_max, 3),
            "savings_potential": round(sigma, 3),
            "savings_scale": round(savings_scale, 3),
            "spread_gate": round(spread_gate, 3),
            "volatility_factor": round(volatility_factor, 3),
            "effective_max_delta_c": round(effective_max_delta, 3),
            "horizon_hours": round(
                len(active_slots) * (slot_duration.total_seconds() / 3600.0), 1
            ),
            "net_degree_hours": round(net_dh, 4),
        }

        _LOGGER.info(
            "PriceDeltaController: built %s plan (%d slots, %.1fh). Avg=%.3f, Min=%.3f, Max=%.3f, Spread=%.1f%%, Scale=%.1f%%, NetDH=%.4f°C·h",
            "forced" if force_recalculate else "new",
            len(active_slots),
            self._stats["horizon_hours"],
            p_avg,
            p_min,
            p_max,
            sigma * 100,
            savings_scale * 100,
            net_dh,
        )
        return True

    def get_delta(self, now: datetime, current_price: Optional[float] = None) -> PriceDeltaResult:
        """
        Get the current price delta for timestamp `now`.

        Looks up the active slot from the pre-computed schedule.
        """
        if not self._schedule:
            fallback_price = current_price if current_price is not None else 0.0
            return PriceDeltaResult(
                delta_c=0.0,
                current_price=fallback_price,
                p_avg=fallback_price,
                p_min=fallback_price,
                p_max=fallback_price,
                savings_potential=0.0,
                horizon_hours=0.0,
                net_horizon_degree_hours=0.0,
                savings_scale=0.0,
                volatility_factor=0.0,
                effective_max_delta_c=0.0,
            )

        matched_delta: Optional[float] = None
        matched_price = current_price if current_price is not None else 0.0

        for slot_info in self._schedule_slots:
            slot_start = datetime.fromisoformat(slot_info["start"])
            if slot_start <= now < slot_start + self._slot_duration:
                matched_delta = slot_info["delta_c"]
                matched_price = slot_info["price"]
                break

        if matched_delta is None:
            # Fallback to closest slot or 0.0
            matched_delta = 0.0

        return PriceDeltaResult(
            delta_c=matched_delta,
            current_price=matched_price,
            p_avg=self._stats["p_avg"],
            p_min=self._stats["p_min"],
            p_max=self._stats["p_max"],
            savings_potential=self._stats["savings_potential"],
            horizon_hours=self._stats["horizon_hours"],
            net_horizon_degree_hours=self._stats["net_degree_hours"],
            savings_scale=self._stats["savings_scale"],
            volatility_factor=self._stats["volatility_factor"],
            effective_max_delta_c=self._stats["effective_max_delta_c"],
        )

    @property
    def schedule_plan(self) -> List[Dict[str, Any]]:
        """Return the pre-computed schedule for UI visualization and debugging."""
        return self._schedule_slots
