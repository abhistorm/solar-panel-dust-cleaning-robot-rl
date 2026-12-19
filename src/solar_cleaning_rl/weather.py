"""Markov weather process: calm / breezy / dust storm / rare rain."""
from __future__ import annotations

from enum import IntEnum

import numpy as np


class Weather(IntEnum):
    CALM = 0
    BREEZY = 1
    STORM = 2
    RAIN = 3


# Rows: current state; columns: next state (CALM, BREEZY, STORM, RAIN).
TRANSITION = np.array([
    [0.80, 0.16, 0.02, 0.02],
    [0.45, 0.45, 0.07, 0.03],
    [0.25, 0.35, 0.38, 0.02],
    [0.55, 0.30, 0.02, 0.13],
], dtype=float)

# Dust deposition multiplier and cloud (irradiance) factor per state.
DEPOSITION_MULTIPLIER = {Weather.CALM: 1.0, Weather.BREEZY: 2.2,
                         Weather.STORM: 9.0, Weather.RAIN: 0.0}
CLOUD_FACTOR = {Weather.CALM: 1.00, Weather.BREEZY: 0.92,
                Weather.STORM: 0.55, Weather.RAIN: 0.35}
RAIN_WASH_FRACTION = 0.35  # fraction of dust rain removes per slot

# Relative solar irradiance across the daylight slots of a day.
SLOT_IRRADIANCE = np.array([0.35, 0.60, 0.85, 1.00, 1.00, 0.90, 0.65, 0.40])


class WeatherProcess:
    """Seeded Markov chain over weather states."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.state = Weather.CALM

    def reset(self) -> Weather:
        # Start mostly calm/breezy; storms develop through the chain.
        self.state = Weather.CALM if self.rng.random() < 0.7 else Weather.BREEZY
        return self.state

    def advance(self) -> Weather:
        # Inverse-CDF sampling (faster than rng.choice with p=).
        draw = self.rng.random()
        cumulative = 0.0
        for nxt, prob in enumerate(TRANSITION[int(self.state)]):
            cumulative += float(prob)
            if draw < cumulative:
                self.state = Weather(nxt)
                return self.state
        self.state = Weather.RAIN
        return self.state

    def irradiance(self, slot_of_day: int, slots_per_day: int) -> float:
        """Relative irradiance in [0, 1] for a daylight slot."""
        if slots_per_day == len(SLOT_IRRADIANCE):
            base = float(SLOT_IRRADIANCE[slot_of_day])
        else:  # generic sine arch for other slot counts
            frac = (slot_of_day + 0.5) / slots_per_day
            base = float(np.sin(np.pi * frac))
        return base * CLOUD_FACTOR[self.state]
