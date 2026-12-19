"""Non-learning baseline policies. Each exposes act(env) -> action int."""
from __future__ import annotations

import numpy as np

from .simulator import Action, N_ACTIONS, SolarFarmEnv


def _needs_refill(env: SolarFarmEnv, water_needed: float = 1.5,
                  battery_needed: float = 12.0) -> bool:
    return (env.robot.water_l < water_needed
            or env.robot.battery < battery_needed)


class DoNothingPolicy:
    """Never clean. Reference point for net energy recovered."""

    name = "do_nothing"

    def reset(self, seed: int) -> None:
        pass

    def act(self, env: SolarFarmEnv) -> int:
        return int(Action.WAIT)


class FixedSchedulePolicy:
    """Sweep a row on a fixed timetable, whatever the dust level."""

    name = "fixed_schedule"

    def __init__(self, sweep_every_slots: int = 12):
        self.sweep_every_slots = sweep_every_slots

    def reset(self, seed: int) -> None:
        pass

    def act(self, env: SolarFarmEnv) -> int:
        if _needs_refill(env, water_needed=env.config.row_sweep_water_per_panel_l
                          * env.config.row_sweep_max_panels):
            return int(Action.REFILL)
        if env.step_count % self.sweep_every_slots == 0:
            return int(Action.ROW_SWEEP)
        return int(Action.WAIT)


class GreedyDirtiestPolicy:
    """Always wet-clean the single dirtiest panel; refill when low."""

    name = "greedy_dirtiest"

    def reset(self, seed: int) -> None:
        pass

    def act(self, env: SolarFarmEnv) -> int:
        if _needs_refill(env):
            return int(Action.REFILL)
        return int(Action.WET_DIRTIEST)


class ThresholdPolicy:
    """Hand-tuned heuristic: cluster-clean only when dust is high."""

    name = "threshold_heuristic"

    def __init__(self, mean_dust_threshold: float = 0.15):
        self.mean_dust_threshold = mean_dust_threshold

    def reset(self, seed: int) -> None:
        pass

    def act(self, env: SolarFarmEnv) -> int:
        if _needs_refill(env, water_needed=env.config.cluster_water_l):
            return int(Action.REFILL)
        if env.dust_field.mean >= self.mean_dust_threshold:
            return int(Action.WET_CLUSTER)
        if env.dust_field.maximum >= 0.45:
            return int(Action.WET_DIRTIEST)
        return int(Action.WAIT)


class RandomPolicy:
    """Uniform random macro-actions (seeded per episode)."""

    name = "random"

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + 999_983)

    def act(self, env: SolarFarmEnv) -> int:
        return int(self.rng.integers(N_ACTIONS))


class AgentPolicy:
    """Adapter so a trained QLambdaAgent matches the policy interface."""

    def __init__(self, agent, name: str = "rl_q_lambda"):
        self.agent = agent
        self.name = name

    def reset(self, seed: int) -> None:
        pass

    def act(self, env: SolarFarmEnv) -> int:
        return self.agent.greedy_action(env.state(), mask=env.action_mask())
