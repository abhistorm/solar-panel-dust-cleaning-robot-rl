"""Episode metrics and aggregation across evaluation seeds."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class EpisodeMetrics:
    """Totals for one simulated episode (default: 30 days)."""

    total_reward: float = 0.0          # shaped RL return (see simulator)
    net_value_usd: float = 0.0         # energy value - operating costs
    operating_cost_usd: float = 0.0
    energy_kwh: float = 0.0            # gross energy generated
    ideal_energy_kwh: float = 0.0      # energy if panels were dust-free
    dust_loss_kwh: float = 0.0         # ideal - actual
    water_used_l: float = 0.0
    distance_m: float = 0.0
    panels_cleaned: int = 0
    refill_trips: int = 0
    downtime_slots: int = 0            # slots spent refilling at depot
    wait_slots: int = 0
    failed_actions: int = 0            # infeasible (empty tank/battery)
    brush_replacements: int = 0
    final_mean_dust: float = 0.0
    storm_slots: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AggregateMetrics:
    """Mean/std of EpisodeMetrics over seeds, plus recovered energy."""

    n_episodes: int
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    net_energy_recovered_kwh: float = 0.0  # vs do-nothing baseline mean

    def to_dict(self) -> dict:
        return {"n_episodes": self.n_episodes, "mean": self.mean,
                "std": self.std,
                "net_energy_recovered_kwh": self.net_energy_recovered_kwh}


def aggregate(episodes: list[EpisodeMetrics],
              do_nothing_mean_energy_kwh: float | None = None
              ) -> AggregateMetrics:
    if not episodes:
        raise ValueError("cannot aggregate zero episodes")
    keys = list(episodes[0].to_dict().keys())
    mean, std = {}, {}
    for key in keys:
        values = np.array([float(getattr(ep, key)) for ep in episodes])
        mean[key] = float(values.mean())
        std[key] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    recovered = 0.0
    if do_nothing_mean_energy_kwh is not None:
        recovered = mean["energy_kwh"] - do_nothing_mean_energy_kwh
    return AggregateMetrics(n_episodes=len(episodes), mean=mean, std=std,
                            net_energy_recovered_kwh=float(recovered))
