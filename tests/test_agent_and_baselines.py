import numpy as np
import pytest

from solar_cleaning_rl import (Action, DoNothingPolicy, FarmConfig,
                               FixedSchedulePolicy, GreedyDirtiestPolicy,
                               QLambdaAgent, RandomPolicy, SolarFarmEnv,
                               ThresholdPolicy, evaluate_policy, train_agent)
from solar_cleaning_rl.metrics import EpisodeMetrics, aggregate


def test_agent_encode_is_bijective_on_small_space():
    agent = QLambdaAgent([2, 3], n_actions=2)
    codes = {agent.encode((a, b)) for a in range(2) for b in range(3)}
    assert codes == set(range(6))
    with pytest.raises(ValueError):
        agent.encode((2, 0))


def test_agent_rejects_bad_hyperparameters():
    with pytest.raises(ValueError):
        QLambdaAgent([2], 2, alpha=0.0)
    with pytest.raises(ValueError):
        QLambdaAgent([2], 2, lam=1.5)


def test_q_update_moves_towards_reward():
    agent = QLambdaAgent([2], n_actions=2, alpha=0.5, gamma=0.0,
                         lam=0.0, epsilon=0.0, q_init=0.0)
    agent.update((0,), 1, reward=10.0, next_state=(1,), done=True)
    assert agent.q[agent.encode((0,)), 1] == pytest.approx(5.0)
    assert agent.greedy_action((0,)) == 1


def test_masked_greedy_action_respects_mask():
    agent = QLambdaAgent([2], n_actions=3, epsilon=0.0, q_init=0.0)
    agent.q[0] = [0.0, 5.0, 1.0]
    assert agent.greedy_action((0,), mask=[True, False, True]) == 2
    with pytest.raises(ValueError):
        agent.act((0,), mask=[False, False, False])


def test_replacing_traces_cap_eligibility_at_one():
    agent = QLambdaAgent([1], n_actions=1, alpha=0.1, gamma=0.97,
                         lam=0.5, epsilon=0.0, q_init=0.0)
    for _ in range(20):  # same abstract state self-looping
        agent.update((0,), 0, reward=-1.0, next_state=(0,), done=False)
    assert all(e <= 1.0 for e in agent.traces.values())
    assert np.isfinite(agent.q).all()


def test_watkins_traces_cleared_after_exploratory_action():
    agent = QLambdaAgent([3], n_actions=2, epsilon=0.0, q_init=0.0)
    agent.update((0,), 0, -1.0, (1,), done=False, exploratory=False)
    assert len(agent.traces) == 1
    agent.update((1,), 1, -1.0, (2,), done=False, exploratory=True)
    assert agent.traces == {}


def test_training_runs_and_returns_finite():
    env = SolarFarmEnv(FarmConfig(days_per_episode=3))
    agent, returns = train_agent(env, episodes=5, seed=0)
    assert len(returns) == 5
    assert np.isfinite(returns).all()
    assert 0.0 < agent.visited_fraction <= 1.0


def test_baselines_pick_expected_actions():
    env = SolarFarmEnv()
    env.reset(2)
    assert DoNothingPolicy().act(env) == int(Action.WAIT)
    assert GreedyDirtiestPolicy().act(env) == int(Action.WET_DIRTIEST)
    assert FixedSchedulePolicy(sweep_every_slots=12).act(env) == int(
        Action.ROW_SWEEP)  # step 0 is a scheduled sweep
    env.robot.water_l = 0.0
    assert GreedyDirtiestPolicy().act(env) == int(Action.REFILL)
    assert ThresholdPolicy().act(env) == int(Action.REFILL)


def test_random_policy_seeded_reproducible():
    env = SolarFarmEnv()
    env.reset(2)
    p1, p2 = RandomPolicy(), RandomPolicy()
    p1.reset(10)
    p2.reset(10)
    assert [p1.act(env) for _ in range(20)] == [p2.act(env)
                                                for _ in range(20)]


def test_fixed_schedule_uses_less_water_than_greedy():
    cfg = FarmConfig()
    seeds = list(range(200, 205))
    fixed = evaluate_policy(FixedSchedulePolicy(), cfg, seeds)
    greedy = evaluate_policy(GreedyDirtiestPolicy(), cfg, seeds)
    assert np.mean([m.water_used_l for m in fixed]) < np.mean(
        [m.water_used_l for m in greedy])
    assert np.mean([m.panels_cleaned for m in greedy]) > np.mean(
        [m.panels_cleaned for m in fixed])


def test_aggregate_metrics_mean_std_and_recovered():
    eps = [EpisodeMetrics(energy_kwh=100.0, water_used_l=10.0),
           EpisodeMetrics(energy_kwh=120.0, water_used_l=20.0)]
    agg = aggregate(eps, do_nothing_mean_energy_kwh=90.0)
    assert agg.mean["energy_kwh"] == pytest.approx(110.0)
    assert agg.mean["water_used_l"] == pytest.approx(15.0)
    assert agg.std["energy_kwh"] > 0
    assert agg.net_energy_recovered_kwh == pytest.approx(20.0)
    with pytest.raises(ValueError):
        aggregate([])
