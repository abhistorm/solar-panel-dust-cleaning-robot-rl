"""Physics-lite simulator of a desert solar farm + cleaning robot.

One step = one daylight decision slot (default 1.5 h, 8 per day, 30-day
episodes). The controller picks a *macro-action* each slot; travel,
water, battery and brush wear are charged for it, then the farm generates
energy under the current weather and dust deposits for the next slot.

Reward (USD-equivalent, shaped) = -(value of energy lost to dust)
    - water cost - robot energy cost - brush wear cost - service cost.
This equals net value minus the dust-free ideal energy value; the ideal
term depends only on weather, not on actions, so subtracting it leaves
the optimal policy unchanged while removing most reward variance.
EpisodeMetrics.net_value_usd reports the unshaped net value.
This is a synthetic simulation: no real farm data is used anywhere.
"""
from __future__ import annotations

from bisect import bisect_right
from enum import IntEnum

import numpy as np

from .config import FarmConfig
from .dust import DustField
from .metrics import EpisodeMetrics
from .robot import DEPOT, Robot
from .weather import Weather, WeatherProcess


class Action(IntEnum):
    WAIT = 0
    WET_DIRTIEST = 1        # travel to dirtiest panel, wet-clean it
    DRY_DIRTIEST = 2        # travel to dirtiest panel, dry-brush it
    WET_NEAREST_DIRTY = 3   # wet-clean nearest panel above a dust threshold
    WET_CLUSTER = 4         # wet-clean dirtiest panel + orthogonal neighbours
    ROW_SWEEP = 5           # wet-clean up to K dirtiest panels in dirtiest row
    REFILL = 6              # return to depot: water + battery (+ brush)


N_ACTIONS = len(Action)
NEAREST_DIRTY_THRESHOLD = 0.12


def _bin(value: float, thresholds: list[float]) -> int:
    return bisect_right(thresholds, value)


class SolarFarmEnv:
    """Gym-style (reset/step) environment, NumPy only."""

    def __init__(self, config: FarmConfig | None = None,
                 include_water_in_state: bool = True,
                 water_cost_per_l: float | None = None):
        self.config = config or FarmConfig()
        self.include_water_in_state = include_water_in_state
        # Training-time override used by the no-water-awareness ablation.
        self.water_cost_per_l = (self.config.water_cost_per_l
                                 if water_cost_per_l is None
                                 else water_cost_per_l)
        self.dust_field = DustField(self.config)
        self.robot = Robot(self.config)
        self.rng = np.random.default_rng(0)
        self.weather = WeatherProcess(self.rng)
        self.step_count = 0
        self.metrics = EpisodeMetrics()
        self.path: list[tuple[int, int]] = [DEPOT]
        self.initial_dust = np.zeros((self.config.rows, self.config.cols))

    # ------------------------------------------------------------------ API
    def reset(self, seed: int) -> tuple[int, ...]:
        self.rng = np.random.default_rng(seed)
        self.weather = WeatherProcess(self.rng)
        self.weather.reset()
        self.dust_field.reset(self.rng)
        self.initial_dust = self.dust_field.dust.copy()
        self.robot.reset()
        self.step_count = 0
        self.metrics = EpisodeMetrics()
        self.path = [DEPOT]
        return self.state()

    @property
    def slot_of_day(self) -> int:
        return self.step_count % self.config.slots_per_day

    @property
    def done(self) -> bool:
        return self.step_count >= self.config.episode_steps

    def state_bin_sizes(self) -> list[int]:
        """Cardinality of each state component (for tabular agents)."""
        sizes = [4, 3]                          # mean dust, dirtiest-row mean
        sizes.append(3 if self.include_water_in_state else 1)
        sizes += [3, 3, 3]                      # battery, weather, episode third
        return sizes

    def state(self) -> tuple[int, ...]:
        """Abstract discrete state for tabular RL.

        (mean-dust bin, dirtiest-row-mean bin, water bin, battery bin,
         weather, episode-progress third)
        Episode progress lets the agent learn that cleaning late in the
        horizon has less time to pay back its water/travel cost.
        """
        cfg = self.config
        dirtiest_row_mean = float(self.dust_field.dust.mean(axis=1).max())
        water_bin = (_bin(self.robot.water_fraction, [0.2, 0.55])
                     if self.include_water_in_state else 0)
        return (
            _bin(self.dust_field.mean, [0.07, 0.13, 0.22]),
            _bin(dirtiest_row_mean, [0.10, 0.20]),
            water_bin,
            _bin(self.robot.battery_fraction, [0.2, 0.55]),
            min(int(self.weather.state), 2),  # storm/rain merged
            min(2, 3 * self.step_count // cfg.episode_steps),
        )

    def action_mask(self) -> list[bool]:
        """Safety interlock: which macro-actions are currently feasible.

        WAIT and REFILL are always feasible. Cleaning actions need enough
        water and battery (travel estimate to the target + action drain).
        Controllers (RL included) may only pick feasible actions; the
        simulator still penalises infeasible picks as a backstop.
        """
        cfg, robot = self.config, self.robot
        centre = self.dust_field.dirtiest()
        travel = robot.travel_battery_cost(*centre)
        row = int(np.argmax(self.dust_field.dust.mean(axis=1)))
        sweep_water = (cfg.row_sweep_water_per_panel_l
                       * cfg.row_sweep_max_panels)
        sweep_travel = robot.travel_battery_cost(row, 0) + (
            cfg.cols * cfg.panel_spacing_m * cfg.travel_battery_per_m)
        mask = [True] * N_ACTIONS
        mask[Action.WET_DIRTIEST] = (robot.water_l >= cfg.wet_water_l
                                     and robot.battery >= travel + cfg.wet_battery)
        mask[Action.DRY_DIRTIEST] = robot.battery >= travel + cfg.dry_battery
        mask[Action.WET_NEAREST_DIRTY] = mask[Action.WET_DIRTIEST]
        mask[Action.WET_CLUSTER] = (robot.water_l >= cfg.cluster_water_l
                                    and robot.battery >= travel + cfg.cluster_battery)
        mask[Action.ROW_SWEEP] = (robot.water_l >= sweep_water
                                  and robot.battery >= sweep_travel + cfg.row_sweep_battery)
        return mask

    # ------------------------------------------------------------- dynamics
    def step(self, action: int) -> tuple[tuple[int, ...], float, bool, dict]:
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        action = Action(int(action))
        cfg = self.config
        info: dict = {"action": action.name, "feasible": True,
                      "water_used_l": 0.0, "distance_m": 0.0,
                      "panels_cleaned": 0}
        cost = self._execute(action, info)

        # Energy generation this slot (post-cleaning dust).
        irradiance = self.weather.irradiance(self.slot_of_day,
                                             cfg.slots_per_day)
        ideal = (cfg.n_panels * cfg.panel_rated_kw * cfg.slot_hours
                 * irradiance)
        dust = self.dust_field.dust
        loss_fraction = (cfg.max_dust_loss_fraction
                         * float(np.mean(dust * np.sqrt(dust))))  # dust^1.5
        energy = ideal * (1.0 - loss_fraction)
        reward = -(ideal - energy) * cfg.energy_price_per_kwh - cost
        operating_cost = cost - (0.0 if info["feasible"]
                                 else cfg.infeasible_penalty)

        m = self.metrics
        m.total_reward += reward
        m.net_value_usd += energy * cfg.energy_price_per_kwh - operating_cost
        m.operating_cost_usd += operating_cost
        m.energy_kwh += energy
        m.ideal_energy_kwh += ideal
        m.dust_loss_kwh += ideal - energy
        m.water_used_l += info["water_used_l"]
        m.distance_m += info["distance_m"]
        m.panels_cleaned += info["panels_cleaned"]
        if self.weather.state is Weather.STORM:
            m.storm_slots += 1
        info.update({"energy_kwh": energy, "ideal_energy_kwh": ideal,
                     "weather": self.weather.state.name,
                     "mean_dust": self.dust_field.mean})

        # Dust deposits (or rain washes), weather advances, time passes.
        self.dust_field.deposit(self.weather.state, self.rng)
        self.weather.advance()
        self.step_count += 1
        if self.done:
            m.final_mean_dust = self.dust_field.mean
        return self.state(), float(reward), self.done, info

    # ------------------------------------------------------------ internals
    def _charge(self, water_l: float, battery_units: float,
                wear: float) -> float:
        """Deduct resources; return USD cost of water+energy+wear."""
        cfg = self.config
        self.robot.water_l = max(0.0, self.robot.water_l - water_l)
        self.robot.battery = max(0.0, self.robot.battery - battery_units)
        wear_added = self.robot.add_wear(wear)
        return (water_l * self.water_cost_per_l
                + battery_units * cfg.robot_energy_cost_per_unit
                + wear_added * cfg.wear_cost_per_unit)

    def _feasible(self, targets: list[tuple[int, int]], water_l: float,
                  action_battery: float) -> bool:
        travel = sum(self.robot.travel_battery_cost(r, c)
                     for r, c in [targets[-1]]) if targets else 0.0
        return (self.robot.water_l >= water_l
                and self.robot.battery >= travel + action_battery)

    def _fail(self, info: dict) -> float:
        info["feasible"] = False
        self.metrics.failed_actions += 1
        return self.config.infeasible_penalty

    def _execute(self, action: Action, info: dict) -> float:
        cfg, robot, dust = self.config, self.robot, self.dust_field
        eff = robot.efficacy_factor()

        if action is Action.WAIT:
            self.metrics.wait_slots += 1
            robot.battery = max(0.0, robot.battery - 0.1)
            return 0.1 * cfg.robot_energy_cost_per_unit

        if action is Action.REFILL:
            dist = robot.move_to(*DEPOT)
            replaced = robot.refill_at_depot()
            self.metrics.refill_trips += 1
            self.metrics.downtime_slots += 1
            self.metrics.brush_replacements += int(replaced)
            info["distance_m"] = dist
            self.path.append(DEPOT)
            travel_cost = (dist * cfg.travel_battery_per_m
                           * cfg.robot_energy_cost_per_unit)
            return cfg.refill_service_cost + travel_cost

        # Cleaning actions: resolve targets first.
        if action in (Action.WET_DIRTIEST, Action.DRY_DIRTIEST,
                      Action.WET_CLUSTER):
            centre = dust.dirtiest()
            targets = [centre]
            if action is Action.WET_CLUSTER:
                r, c = centre
                targets += [(r + dr, c + dc) for dr, dc in
                            ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if 0 <= r + dr < cfg.rows
                            and 0 <= c + dc < cfg.cols]
            water = {Action.WET_DIRTIEST: cfg.wet_water_l,
                     Action.DRY_DIRTIEST: 0.0,
                     Action.WET_CLUSTER: cfg.cluster_water_l}[action]
            battery = {Action.WET_DIRTIEST: cfg.wet_battery,
                       Action.DRY_DIRTIEST: cfg.dry_battery,
                       Action.WET_CLUSTER: cfg.cluster_battery}[action]
            efficacy = {Action.WET_DIRTIEST: cfg.wet_efficacy,
                        Action.DRY_DIRTIEST: cfg.dry_efficacy,
                        Action.WET_CLUSTER: cfg.cluster_efficacy}[action]
            wear = {Action.WET_DIRTIEST: 0.015, Action.DRY_DIRTIEST: 0.04,
                    Action.WET_CLUSTER: 0.025}[action]
        elif action is Action.WET_NEAREST_DIRTY:
            target = self._nearest_dirty()
            if target is None:  # nothing dirty enough: idle this slot
                self.metrics.wait_slots += 1
                return 0.0
            targets, water = [target], cfg.wet_water_l
            battery, efficacy, wear = cfg.wet_battery, cfg.wet_efficacy, 0.015
        elif action is Action.ROW_SWEEP:
            row = int(np.argmax(dust.dust.mean(axis=1)))
            cols = np.argsort(-dust.dust[row])[:cfg.row_sweep_max_panels]
            targets = [(row, int(c)) for c in sorted(cols)]
            water = cfg.row_sweep_water_per_panel_l * len(targets)
            battery, efficacy, wear = (cfg.row_sweep_battery,
                                       cfg.row_sweep_efficacy, 0.04)
        else:  # pragma: no cover - enum is exhaustive
            raise ValueError(action)

        if not self._feasible(targets, water, battery):
            return self._fail(info)

        # Travel: to first target, then along any remaining targets.
        distance = robot.move_to(*targets[0])
        for r, c in targets[1:]:
            distance += robot.move_to(r, c)
        for r, c in targets:
            dust.clean(r, c, efficacy * eff)
        self.path.append(robot.position)
        info.update({"water_used_l": water, "distance_m": distance,
                     "panels_cleaned": len(targets)})
        travel_battery = distance * cfg.travel_battery_per_m
        # move_to already drained travel battery; charge the rest + costs.
        return self._charge(water, battery, wear) + (
            travel_battery * cfg.robot_energy_cost_per_unit)

    def _nearest_dirty(self) -> tuple[int, int] | None:
        dust = self.dust_field.dust
        rows, cols = np.where(dust >= NEAREST_DIRTY_THRESHOLD)
        if len(rows) == 0:
            return None
        dists = (np.abs(rows - self.robot.row)
                 + np.abs(cols - self.robot.col))
        # Tie-break towards dirtier panels.
        score = dists - 2.0 * dust[rows, cols]
        idx = int(np.argmin(score))
        return int(rows[idx]), int(cols[idx])
