"""Configuration for the solar-farm cleaning-robot simulator.

All numbers are *synthetic, physics-lite* modelling choices, chosen to be
order-of-magnitude plausible for a desert solar farm (panel rating, slot
length, water per wet clean) rather than fitted to any real site.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FarmConfig:
    # Farm geometry -------------------------------------------------------
    rows: int = 6
    cols: int = 12
    panel_spacing_m: float = 3.0

    # Time ----------------------------------------------------------------
    slots_per_day: int = 8          # daylight decision slots
    days_per_episode: int = 30
    slot_hours: float = 1.5

    # Panels / energy -----------------------------------------------------
    panel_rated_kw: float = 0.45
    max_dust_loss_fraction: float = 0.50   # output loss at dust == 1
    energy_price_per_kwh: float = 0.16     # USD

    # Robot resources -----------------------------------------------------
    battery_capacity: float = 60.0         # abstract charge units
    water_capacity_l: float = 24.0
    travel_battery_per_m: float = 0.15
    robot_energy_cost_per_unit: float = 0.005  # USD per battery unit used

    # Cleaning actions ----------------------------------------------------
    wet_water_l: float = 1.5
    wet_battery: float = 2.0
    wet_efficacy: float = 0.92
    dry_battery: float = 1.5
    dry_efficacy: float = 0.50
    cluster_water_l: float = 5.0
    cluster_battery: float = 6.0
    cluster_efficacy: float = 0.70
    row_sweep_max_panels: int = 5
    row_sweep_water_per_panel_l: float = 1.3
    row_sweep_battery: float = 10.0
    row_sweep_efficacy: float = 0.85

    # Costs ---------------------------------------------------------------
    water_cost_per_l: float = 0.07         # trucked desert water, USD/L
    wear_cost_per_unit: float = 2.00       # brush amortisation, USD
    refill_service_cost: float = 1.50      # USD per depot visit
    infeasible_penalty: float = 0.05       # USD-equivalent reward penalty

    # Dust ----------------------------------------------------------------
    base_deposition_per_slot: float = 0.0035

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if self.slots_per_day <= 0 or self.days_per_episode <= 0:
            raise ValueError("episode length must be positive")
        if not 0.0 < self.max_dust_loss_fraction <= 1.0:
            raise ValueError("max_dust_loss_fraction must be in (0, 1]")
        for name in ("wet_efficacy", "dry_efficacy", "cluster_efficacy",
                     "row_sweep_efficacy"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.water_capacity_l <= 0 or self.battery_capacity <= 0:
            raise ValueError("robot capacities must be positive")

    @property
    def n_panels(self) -> int:
        return self.rows * self.cols

    @property
    def episode_steps(self) -> int:
        return self.slots_per_day * self.days_per_episode
