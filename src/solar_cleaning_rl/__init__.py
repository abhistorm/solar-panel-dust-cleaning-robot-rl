"""RL controller for an autonomous solar-panel cleaning robot.

Synthetic, physics-lite simulation with tabular Q(lambda) from scratch.
"""
from .agent import QLambdaAgent, train_agent
from .baselines import (AgentPolicy, DoNothingPolicy, FixedSchedulePolicy,
                        GreedyDirtiestPolicy, RandomPolicy, ThresholdPolicy)
from .config import FarmConfig
from .evaluation import evaluate_policy, run_episode, run_experiment
from .simulator import Action, SolarFarmEnv

__all__ = [
    "Action", "AgentPolicy", "DoNothingPolicy", "FarmConfig",
    "FixedSchedulePolicy", "GreedyDirtiestPolicy", "QLambdaAgent",
    "RandomPolicy", "SolarFarmEnv", "ThresholdPolicy", "evaluate_policy",
    "run_episode", "run_experiment", "train_agent",
]
