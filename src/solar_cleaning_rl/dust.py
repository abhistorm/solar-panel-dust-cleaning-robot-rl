"""Spatial dust field over the panel grid."""
from __future__ import annotations

import numpy as np

from .config import FarmConfig
from .weather import DEPOSITION_MULTIPLIER, RAIN_WASH_FRACTION, Weather


class DustField:
    """Dust level per panel in [0, 1] with spatial susceptibility.

    Windward (row 0) and edge panels accumulate dust faster, modelling a
    prevailing wind across the farm. Susceptibility is fixed per site
    layout (seeded once per episode for slight site variation).
    """

    def __init__(self, config: FarmConfig):
        self.config = config
        self.dust = np.zeros((config.rows, config.cols))
        self.susceptibility = np.ones((config.rows, config.cols))

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        cfg = self.config
        row_factor = np.linspace(1.6, 0.7, cfg.rows)[:, None]
        col_factor = np.ones((1, cfg.cols))
        col_factor[0, 0] = col_factor[0, -1] = 1.25  # exposed edges
        jitter = rng.uniform(0.85, 1.15, size=(cfg.rows, cfg.cols))
        self.susceptibility = row_factor * col_factor * jitter
        # Initial soiling: heavier on the windward side.
        base = rng.uniform(0.05, 0.30, size=(cfg.rows, cfg.cols))
        self.dust = np.clip(base * np.linspace(1.4, 0.8, cfg.rows)[:, None],
                            0.0, 1.0)
        return self.dust

    def deposit(self, weather: Weather, rng: np.random.Generator) -> None:
        """Advance dust by one slot under the given weather."""
        if weather is Weather.RAIN:
            self.dust *= (1.0 - RAIN_WASH_FRACTION)
            return
        mult = DEPOSITION_MULTIPLIER[weather]
        noise = rng.uniform(0.7, 1.3, size=self.dust.shape)
        # Storms deposit with a windward gradient on top of susceptibility.
        gradient = np.ones_like(self.dust)
        if weather is Weather.STORM:
            gradient = np.linspace(1.5, 0.6, self.config.rows)[:, None]
        increment = (self.config.base_deposition_per_slot * mult
                     * self.susceptibility * gradient * noise)
        # Deposition slows as panels approach saturation.
        self.dust = np.clip(self.dust + increment * (1.0 - self.dust),
                            0.0, 1.0)

    def clean(self, row: int, col: int, efficacy: float) -> float:
        """Clean one panel; returns dust removed."""
        before = float(self.dust[row, col])
        self.dust[row, col] = before * (1.0 - efficacy)
        return before - float(self.dust[row, col])

    @property
    def mean(self) -> float:
        return float(self.dust.mean())

    @property
    def maximum(self) -> float:
        return float(self.dust.max())

    def dirtiest(self) -> tuple[int, int]:
        idx = int(np.argmax(self.dust))
        return divmod(idx, self.config.cols)
