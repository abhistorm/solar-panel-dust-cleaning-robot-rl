"""Cleaning robot state: position, battery, water tank, brush wear."""
from __future__ import annotations

from dataclasses import dataclass

from .config import FarmConfig

DEPOT = (-1, 0)  # just outside the windward corner of the grid


@dataclass
class Robot:
    config: FarmConfig
    row: int = DEPOT[0]
    col: int = DEPOT[1]
    battery: float = 0.0
    water_l: float = 0.0
    brush_wear: float = 0.0  # 0 = new brush, 1 = fully worn

    def reset(self) -> None:
        self.row, self.col = DEPOT
        self.battery = self.config.battery_capacity
        self.water_l = self.config.water_capacity_l
        self.brush_wear = 0.0

    @property
    def position(self) -> tuple[int, int]:
        return (self.row, self.col)

    @property
    def at_depot(self) -> bool:
        return self.position == DEPOT

    @property
    def water_fraction(self) -> float:
        return self.water_l / self.config.water_capacity_l

    @property
    def battery_fraction(self) -> float:
        return self.battery / self.config.battery_capacity

    def distance_to(self, row: int, col: int) -> float:
        """Manhattan travel distance in metres along panel rows."""
        cells = abs(row - self.row) + abs(col - self.col)
        return cells * self.config.panel_spacing_m

    def travel_battery_cost(self, row: int, col: int) -> float:
        return self.distance_to(row, col) * self.config.travel_battery_per_m

    def move_to(self, row: int, col: int) -> float:
        """Move to a cell, draining battery; returns distance travelled (m)."""
        dist = self.distance_to(row, col)
        self.battery = max(0.0, self.battery
                           - dist * self.config.travel_battery_per_m)
        self.row, self.col = row, col
        return dist

    def efficacy_factor(self) -> float:
        """Cleaning efficacy multiplier degraded by brush wear."""
        return 1.0 - 0.4 * self.brush_wear

    def add_wear(self, amount: float) -> float:
        before = self.brush_wear
        self.brush_wear = min(1.0, self.brush_wear + amount)
        return self.brush_wear - before

    def refill_at_depot(self) -> bool:
        """Refill water/battery; replace brush if badly worn.

        Returns True if the brush was replaced.
        """
        self.water_l = self.config.water_capacity_l
        self.battery = self.config.battery_capacity
        replaced = self.brush_wear > 0.6
        if replaced:
            self.brush_wear = 0.0
        return replaced
