"""Held-out-seed evaluation and the full experiment pipeline."""
from __future__ import annotations

import time

import numpy as np

from .agent import train_agent
from .baselines import (AgentPolicy, DoNothingPolicy, FixedSchedulePolicy,
                        GreedyDirtiestPolicy, RandomPolicy, ThresholdPolicy)
from .config import FarmConfig
from .metrics import AggregateMetrics, EpisodeMetrics, aggregate
from .simulator import SolarFarmEnv

TRAIN_SEED_START = 0
EVAL_SEED_START = 10_000  # held out: never used in training


def run_episode(policy, env: SolarFarmEnv, seed: int) -> EpisodeMetrics:
    policy.reset(seed)
    env.reset(seed)
    done = False
    while not done:
        _, _, done, _ = env.step(policy.act(env))
    return env.metrics


def evaluate_policy(policy, config: FarmConfig, seeds: list[int],
                    ) -> list[EpisodeMetrics]:
    env = SolarFarmEnv(config)
    return [run_episode(policy, env, seed) for seed in seeds]


def moving_average(values: list[float], window: int = 25) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return [float(arr.mean())] if len(arr) else []
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid").tolist()


def run_experiment(train_episodes: int = 900, eval_episodes: int = 40,
                   config: FarmConfig | None = None) -> dict:
    """Train RL (+ ablations), evaluate everything on held-out seeds.

    Returns a JSON-serialisable dict with real measured metrics, plus
    non-serialised artefacts under "_artefacts" for plotting.
    """
    config = config or FarmConfig()
    started = time.time()
    eval_seeds = list(range(EVAL_SEED_START, EVAL_SEED_START + eval_episodes))

    # --- Train main agent and ablations -----------------------------------
    env = SolarFarmEnv(config)
    agent, returns = train_agent(env, episodes=train_episodes,
                                 seed=TRAIN_SEED_START)

    # Ablation 1: no water awareness in the state representation.
    env_no_water = SolarFarmEnv(config, include_water_in_state=False)
    agent_no_water, _ = train_agent(env_no_water, episodes=train_episodes,
                                    seed=TRAIN_SEED_START)
    # NOTE: evaluated in a normal env; its state simply ignores water.
    # Ablation 2: plain Q-learning (lambda = 0, no eligibility traces).
    env_q = SolarFarmEnv(config)
    agent_q, _ = train_agent(env_q, episodes=train_episodes,
                             seed=TRAIN_SEED_START, lam=0.0)

    policies = [
        AgentPolicy(agent, name="rl_q_lambda"),
        AgentPolicy(agent_no_water, name="ablation_no_water_state"),
        AgentPolicy(agent_q, name="ablation_q_lambda0"),
        GreedyDirtiestPolicy(),
        ThresholdPolicy(),
        FixedSchedulePolicy(),
        RandomPolicy(),
        DoNothingPolicy(),
    ]

    # --- Evaluate all policies on the same held-out weather seeds ---------
    raw: dict[str, list[EpisodeMetrics]] = {}
    for policy in policies:
        if policy.name == "ablation_no_water_state":
            eval_env = SolarFarmEnv(config, include_water_in_state=False)
            raw[policy.name] = [run_episode(policy, eval_env, s)
                                for s in eval_seeds]
        else:
            raw[policy.name] = evaluate_policy(policy, config, eval_seeds)

    do_nothing_energy = float(np.mean(
        [m.energy_kwh for m in raw["do_nothing"]]))
    results: dict[str, AggregateMetrics] = {
        name: aggregate(eps, do_nothing_energy)
        for name, eps in raw.items()
    }

    # One illustrative RL episode for the dust-map / path figure.
    demo_env = SolarFarmEnv(config)
    demo_policy = AgentPolicy(agent)
    run_episode(demo_policy, demo_env, EVAL_SEED_START)
    demo = {
        "initial_dust": demo_env.initial_dust.copy(),
        "final_dust": demo_env.dust_field.dust.copy(),
        "path": list(demo_env.path),
        "metrics": demo_env.metrics,
    }

    return {
        "config": {
            "rows": config.rows, "cols": config.cols,
            "days_per_episode": config.days_per_episode,
            "slots_per_day": config.slots_per_day,
            "train_episodes": train_episodes,
            "eval_episodes": eval_episodes,
            "train_seed_start": TRAIN_SEED_START,
            "eval_seed_start": EVAL_SEED_START,
            "synthetic_simulation": True,
        },
        "training": {
            "episode_returns": [float(r) for r in returns],
            "return_first_25_mean": float(np.mean(returns[:25])),
            "return_last_25_mean": float(np.mean(returns[-25:])),
            "state_space_size": agent.n_states,
            "visited_state_fraction": agent.visited_fraction,
        },
        "policies": {name: agg.to_dict() for name, agg in results.items()},
        "runtime_seconds": time.time() - started,
        "_artefacts": {"demo": demo, "agent": agent},
    }
