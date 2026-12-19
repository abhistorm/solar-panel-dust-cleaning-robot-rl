"""Tabular Watkins Q(lambda) with replacing traces, from scratch.

States are tuples of small integers (see SolarFarmEnv.state); they are
encoded to a flat index by mixed-radix arithmetic. Eligibility traces are
kept in a sparse dict so each update touches only recently visited
state-action pairs.
"""
from __future__ import annotations

import numpy as np


class QLambdaAgent:
    def __init__(self, state_bin_sizes: list[int], n_actions: int,
                 alpha: float = 0.15, gamma: float = 0.97,
                 lam: float = 0.8, epsilon: float = 1.0,
                 seed: int = 0, q_init: float = -25.0):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
            raise ValueError("gamma and lam must be in [0, 1]")
        self.bin_sizes = list(state_bin_sizes)
        self.n_actions = n_actions
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.n_states = int(np.prod(self.bin_sizes))
        # Rewards are negative (dust-loss value + costs); the discounted
        # return scale is roughly -20..-50. Initialising at 0 would make
        # untried actions look best in every unseen state, so Q starts
        # pessimistically at q_init and exploration is epsilon-driven.
        self.q = np.full((self.n_states, n_actions), q_init)
        self.traces: dict[tuple[int, int], float] = {}
        self.visited_states: set[int] = set()
        # Mixed-radix strides for state encoding.
        self._strides = []
        stride = 1
        for size in reversed(self.bin_sizes):
            self._strides.append(stride)
            stride *= size
        self._strides.reverse()

    def encode(self, state: tuple[int, ...]) -> int:
        if len(state) != len(self.bin_sizes):
            raise ValueError("state length does not match bin sizes")
        idx = 0
        for value, size, stride in zip(state, self.bin_sizes, self._strides):
            if not 0 <= value < size:
                raise ValueError(f"state component {value} out of [0, {size})")
            idx += value * stride
        return idx

    def act(self, state: tuple[int, ...], explore: bool = True,
            mask: list[bool] | None = None) -> int:
        allowed = ([a for a in range(self.n_actions) if mask[a]]
                   if mask is not None else list(range(self.n_actions)))
        if not allowed:
            raise ValueError("action mask forbids every action")
        if explore and self.rng.random() < self.epsilon:
            return int(allowed[self.rng.integers(len(allowed))])
        q_values = self.q[self.encode(state)]
        return int(max(allowed, key=lambda a: q_values[a]))

    def greedy_action(self, state: tuple[int, ...],
                      mask: list[bool] | None = None) -> int:
        return self.act(state, explore=False, mask=mask)

    def reset_traces(self) -> None:
        self.traces.clear()

    def update(self, state: tuple[int, ...], action: int, reward: float,
               next_state: tuple[int, ...], done: bool,
               exploratory: bool = False) -> float:
        """One Watkins Q(lambda) update; returns the TD error.

        Traces are cleared after an exploratory (non-greedy) action, so
        credit is only assigned along greedy trajectories.
        """
        s, s_next = self.encode(state), self.encode(next_state)
        self.visited_states.add(s)
        best_next = 0.0 if done else float(np.max(self.q[s_next]))
        td_error = reward + self.gamma * best_next - self.q[s, action]
        # Replacing traces: eligibility capped at 1. Accumulating traces
        # diverge here because abstract states self-loop (e.g. WAIT keeps
        # the same bins), letting eligibility grow past 4.
        self.traces[(s, action)] = 1.0
        decay = self.gamma * self.lam
        for (ts, ta), eligibility in list(self.traces.items()):
            self.q[ts, ta] += self.alpha * td_error * eligibility
            new_eligibility = eligibility * decay
            if new_eligibility < 1e-2:
                del self.traces[(ts, ta)]
            else:
                self.traces[(ts, ta)] = new_eligibility
        if done or exploratory:
            self.reset_traces()
        return float(td_error)

    @property
    def visited_fraction(self) -> float:
        return len(self.visited_states) / self.n_states


def train_agent(env, episodes: int = 600, seed: int = 0,
                alpha_start: float = 0.05, alpha_end: float = 0.006,
                epsilon_start: float = 0.9, epsilon_end: float = 0.03,
                gamma: float = 0.97, lam: float = 0.5,
                ) -> tuple[QLambdaAgent, list[float]]:
    """Train on episodes seeded seed, seed+1, ...; return agent + returns."""
    from .simulator import N_ACTIONS

    agent = QLambdaAgent(env.state_bin_sizes(), N_ACTIONS,
                         alpha=alpha_start, gamma=gamma, lam=lam,
                         epsilon=epsilon_start, seed=seed)
    returns: list[float] = []
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        agent.alpha = alpha_start + frac * (alpha_end - alpha_start)
        agent.epsilon = epsilon_end + (epsilon_start - epsilon_end) * (
            (1.0 - frac) ** 2)
        state = env.reset(seed + ep)
        agent.reset_traces()
        total, done = 0.0, False
        while not done:
            mask = env.action_mask()
            greedy = agent.greedy_action(state, mask=mask)
            action = agent.act(state, explore=True, mask=mask)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done,
                         exploratory=(action != greedy))
            state, total = next_state, total + reward
        returns.append(total)
    agent.epsilon = 0.0
    return agent, returns
