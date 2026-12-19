import numpy as np
import pytest

from solar_cleaning_rl import Action, FarmConfig, SolarFarmEnv
from solar_cleaning_rl.dust import DustField
from solar_cleaning_rl.robot import DEPOT, Robot
from solar_cleaning_rl.weather import Weather, WeatherProcess


def test_config_defaults_and_derived():
    cfg = FarmConfig()
    assert cfg.n_panels == 72
    assert cfg.episode_steps == 240


def test_config_validation():
    with pytest.raises(ValueError):
        FarmConfig(rows=0)
    with pytest.raises(ValueError):
        FarmConfig(wet_efficacy=1.5)
    with pytest.raises(ValueError):
        FarmConfig(water_capacity_l=0)


def test_reset_is_deterministic_per_seed():
    env = SolarFarmEnv()
    env.reset(42)
    first = env.dust_field.dust.copy()
    env.reset(42)
    assert np.allclose(first, env.dust_field.dust)
    env.reset(43)
    assert not np.allclose(first, env.dust_field.dust)


def test_initial_dust_in_unit_range_and_windward_heavier():
    env = SolarFarmEnv()
    env.reset(7)
    dust = env.dust_field.dust
    assert dust.min() >= 0.0 and dust.max() <= 1.0
    assert dust[0].mean() > dust[-1].mean()


def test_state_components_within_bin_sizes():
    env = SolarFarmEnv()
    env.reset(3)
    for _ in range(50):
        state = env.state()
        assert len(state) == len(env.state_bin_sizes())
        for value, size in zip(state, env.state_bin_sizes()):
            assert 0 <= value < size
        env.step(int(Action.WAIT))


def test_no_water_state_collapses_water_bin():
    env = SolarFarmEnv(include_water_in_state=False)
    env.reset(3)
    assert env.state_bin_sizes()[2] == 1
    assert env.state()[2] == 0


def test_episode_ends_after_configured_steps():
    cfg = FarmConfig(days_per_episode=2, slots_per_day=4)
    env = SolarFarmEnv(cfg)
    env.reset(0)
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(int(Action.WAIT))
        steps += 1
    assert steps == 8
    with pytest.raises(RuntimeError):
        env.step(int(Action.WAIT))


def test_wait_uses_no_water_and_cleans_nothing():
    env = SolarFarmEnv()
    env.reset(1)
    _, _, _, info = env.step(int(Action.WAIT))
    assert info["water_used_l"] == 0.0
    assert info["panels_cleaned"] == 0
    assert env.metrics.wait_slots == 1


def test_wet_clean_reduces_dirtiest_panel_and_uses_water():
    env = SolarFarmEnv()
    env.reset(1)
    before = env.dust_field.maximum
    _, _, _, info = env.step(int(Action.WET_DIRTIEST))
    assert info["feasible"] and info["panels_cleaned"] == 1
    assert info["water_used_l"] == env.config.wet_water_l
    assert env.robot.water_l == (env.config.water_capacity_l
                                 - env.config.wet_water_l)


def test_dry_clean_uses_no_water_but_adds_more_wear():
    env = SolarFarmEnv()
    env.reset(1)
    env.step(int(Action.DRY_DIRTIEST))
    assert env.robot.water_l == env.config.water_capacity_l
    assert env.robot.brush_wear == pytest.approx(0.04)


def test_cluster_cleans_centre_plus_neighbours():
    env = SolarFarmEnv()
    env.reset(5)
    # Force dirtiest panel to an interior cell for a full cluster.
    env.dust_field.dust[:] = 0.1
    env.dust_field.dust[3, 6] = 0.9
    _, _, _, info = env.step(int(Action.WET_CLUSTER))
    assert info["panels_cleaned"] == 5
    assert env.dust_field.dust[3, 6] < 0.9 * 0.5


def test_row_sweep_cleans_up_to_k_panels_in_one_row():
    env = SolarFarmEnv()
    env.reset(5)
    _, _, _, info = env.step(int(Action.ROW_SWEEP))
    assert info["panels_cleaned"] == env.config.row_sweep_max_panels
    assert info["water_used_l"] == pytest.approx(
        env.config.row_sweep_water_per_panel_l
        * env.config.row_sweep_max_panels)


def test_infeasible_action_when_tank_empty_is_penalised():
    env = SolarFarmEnv()
    env.reset(1)
    env.robot.water_l = 0.0
    _, reward, _, info = env.step(int(Action.WET_DIRTIEST))
    assert not info["feasible"]
    assert env.metrics.failed_actions == 1
    assert reward < 0


def test_refill_restores_resources_and_counts_downtime():
    env = SolarFarmEnv()
    env.reset(1)
    env.robot.water_l = 1.0
    env.robot.battery = 5.0
    env.robot.brush_wear = 0.9
    env.step(int(Action.REFILL))
    assert env.robot.water_l == env.config.water_capacity_l
    assert env.robot.battery == env.config.battery_capacity
    assert env.robot.brush_wear == 0.0  # worn brush replaced
    assert env.metrics.refill_trips == 1
    assert env.metrics.downtime_slots == 1
    assert env.robot.position == DEPOT


def test_action_mask_blocks_wet_actions_without_water():
    env = SolarFarmEnv()
    env.reset(1)
    env.robot.water_l = 0.0
    mask = env.action_mask()
    assert mask[Action.WAIT] and mask[Action.REFILL]
    assert mask[Action.DRY_DIRTIEST]
    assert not mask[Action.WET_DIRTIEST]
    assert not mask[Action.WET_CLUSTER]
    assert not mask[Action.ROW_SWEEP]


def test_energy_never_exceeds_ideal_and_loss_nonnegative():
    env = SolarFarmEnv()
    env.reset(9)
    done = False
    while not done:
        _, _, done, info = env.step(int(Action.WAIT))
        assert 0 <= info["energy_kwh"] <= info["ideal_energy_kwh"]
    m = env.metrics
    assert m.dust_loss_kwh == pytest.approx(
        m.ideal_energy_kwh - m.energy_kwh)
    assert m.energy_kwh > 0


def test_cleaning_farm_generates_more_than_do_nothing_same_seed():
    from solar_cleaning_rl import (DoNothingPolicy, GreedyDirtiestPolicy,
                                   evaluate_policy)
    cfg = FarmConfig()
    greedy = evaluate_policy(GreedyDirtiestPolicy(), cfg, [100, 101])
    idle = evaluate_policy(DoNothingPolicy(), cfg, [100, 101])
    assert np.mean([m.energy_kwh for m in greedy]) > np.mean(
        [m.energy_kwh for m in idle])
    assert np.mean([m.water_used_l for m in greedy]) > 0


def test_storm_deposits_more_dust_than_calm():
    cfg = FarmConfig()
    rng = np.random.default_rng(0)
    calm, storm = DustField(cfg), DustField(cfg)
    calm.reset(np.random.default_rng(1))
    storm.reset(np.random.default_rng(1))
    calm.dust[:] = storm.dust[:] = 0.1
    calm.deposit(Weather.CALM, np.random.default_rng(2))
    storm.deposit(Weather.STORM, np.random.default_rng(2))
    assert storm.mean > calm.mean > 0.1


def test_rain_washes_dust():
    field = DustField(FarmConfig())
    field.reset(np.random.default_rng(1))
    before = field.mean
    field.deposit(Weather.RAIN, np.random.default_rng(2))
    assert field.mean == pytest.approx(before * 0.65)


def test_weather_irradiance_bounds_and_storm_dimmer():
    proc = WeatherProcess(np.random.default_rng(0))
    proc.state = Weather.CALM
    calm = proc.irradiance(3, 8)
    proc.state = Weather.STORM
    storm = proc.irradiance(3, 8)
    assert 0 < storm < calm <= 1.0


def test_robot_travel_distance_and_battery_drain():
    robot = Robot(FarmConfig())
    robot.reset()
    dist = robot.move_to(2, 3)  # from depot (-1, 0): 6 cells * 3 m
    assert dist == pytest.approx(18.0)
    assert robot.battery < robot.config.battery_capacity
    assert robot.efficacy_factor() == 1.0
    robot.brush_wear = 1.0
    assert robot.efficacy_factor() == pytest.approx(0.6)
