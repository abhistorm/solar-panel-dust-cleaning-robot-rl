# Solar Panel Dust-Cleaning Robot — RL Controller

A reinforcement-learning controller for an autonomous cleaning robot on a
desert solar farm, built from scratch in NumPy: a physics-lite simulator
(spatial dust, Markov weather with dust storms, robot battery / water tank /
brush wear), a tabular **Watkins Q(λ)** agent with replacing eligibility
traces and action masking, and five baseline policies — all evaluated on
held-out weather seeds.

> **Honest headline:** in this synthetic simulation the RL policy beats
> do-nothing, random and a cluster-threshold heuristic on net value, but it
> **narrowly loses to a fixed cleaning schedule and to greedy
> dirtiest-first** (≈1% behind). The interesting result is *how* it gets
> close: similar net value to the schedule while adapting cleaning to dust
> and resource levels, using far less water than greedy. All data is
> synthetic; no real farm data is used anywhere.

![Policy comparison](docs/images/policy_comparison.png)

## Problem

Dust ("soiling") on panels cuts energy yield, and in a desert it accumulates
fast — especially on the windward rows and during dust storms. Cleaning
recovers yield but costs water (trucked in, expensive), battery, brush wear
and robot downtime for refills. Clean too rarely and yield bleeds away;
clean too often (or the wrong panels, or right before a storm) and you burn
water and wear for almost no recovered energy. The controller must decide,
each daylight slot, *whether* to clean, *how* (wet / dry / cluster / row
sweep) and *when* to return to the depot.

## Simulator design

One episode = 30 days × 8 daylight decision slots (1.5 h each) on a
6 × 12 panel grid (72 panels, 450 W rated each, 3 m spacing).

- **Dust field** (`dust.py`): per-panel dust in [0, 1] with spatial
  susceptibility — windward row and exposed edges accumulate up to ~2×
  faster. Deposition saturates as panels get dirty.
- **Weather** (`weather.py`): Markov chain over calm / breezy / dust storm /
  rare rain. Storms deposit dust at 9× the calm rate with a windward
  gradient and cut irradiance; rain washes off 35% of dust but is cloudy.
  Irradiance follows a diurnal arch across the 8 slots.
- **Energy**: output = rated × irradiance × (1 − 0.5 · mean(dust^1.5)).
  Energy price $0.16/kWh.
- **Robot** (`robot.py`): position, battery (60 units), water tank (24 L),
  brush wear (cleaning efficacy degrades up to 40%; worn brushes are
  replaced at the depot). Travel drains battery by Manhattan distance.
- **Costs**: water $0.07/L, robot energy, brush-wear amortisation, and a
  $1.50 service cost per depot refill (which also costs the slot —
  downtime).

### Macro-actions

| Action | Effect | Water | Notes |
|---|---|---|---|
| `WAIT` | idle | 0 | saves resources |
| `WET_DIRTIEST` | travel to dirtiest panel, wet-clean (92% efficacy) | 1.5 L | |
| `DRY_DIRTIEST` | dry-brush dirtiest panel (50% efficacy) | 0 | more brush wear |
| `WET_NEAREST_DIRTY` | wet-clean nearest panel above dust 0.12 | 1.5 L | less travel |
| `WET_CLUSTER` | wet-clean dirtiest panel + orthogonal neighbours (70%) | 5.0 L | up to 5 panels |
| `ROW_SWEEP` | wet-clean 5 dirtiest panels of the dirtiest row (85%) | 6.5 L | batch efficiency |
| `REFILL` | return to depot: water + battery (+ brush if worn) | — | downtime slot |

A **safety interlock** (`SolarFarmEnv.action_mask`) forbids cleaning actions
the robot cannot afford (water/battery); every controller, RL included,
only picks feasible actions.

## RL formulation

- **State abstraction** (972 states): binned mean dust (4), dirtiest-row mean
  dust (3), water level (3), battery level (3), weather (3, storm/rain
  merged), episode-progress third (3). Episode progress lets the agent learn
  that late-horizon cleaning has less time to pay back its cost.
- **Reward** (shaped): `−(value of energy lost to dust) − operating costs`.
  This equals net value minus the dust-free ideal energy value; the ideal
  term depends only on weather, not actions, so the optimal policy is
  unchanged while most reward variance is removed. Unshaped net value is
  reported separately in the metrics.
- **Agent**: Watkins Q(λ) from scratch (`agent.py`), γ = 0.97, λ = 0.5,
  ε-greedy (0.9 → 0.03), α 0.05 → 0.006, 900 training episodes on seeds
  0–899. Two implementation details mattered and are documented in code:
  *replacing* traces (accumulating traces diverge here because abstract
  states self-loop, letting eligibility grow past 4) and pessimistic Q
  initialisation (−25; rewards are negative, so Q = 0 makes every untried
  action look best in unseen states).

### Baselines

Fixed schedule (row sweep every 12 slots), greedy dirtiest-first (always
wet-clean the dirtiest panel), threshold heuristic (cluster-clean when mean
dust ≥ 0.15), uniform random, and do-nothing (reference for net energy
recovered). Ablations: RL with **no water level in the state**, and plain
Q-learning (**λ = 0**, no eligibility traces).

## Results (synthetic simulation, held-out seeds)

Mean over 40 held-out weather seeds (10000–10039), never used in training.
Full numbers in [`results.json`](results.json).

| Policy | Net value $/30 d | Energy kWh | Recovered vs do-nothing kWh | Water L | Distance m | Panels cleaned | Refills | Final mean dust |
|---|---|---|---|---|---|---|---|---|
| **RL Q(λ)** | **1111.44 ± 32.05** | 7136 | 307 | 140 | 1454 | 133 | 9.6 | 0.43 |
| Ablation: no water in state | 1103.51 ± 32.61 | 7127 | 299 | 133 | 1856 | 125 | 13.4 | 0.36 |
| Ablation: Q-learning λ=0 | 1092.51 ± 42.85 | 6849 | 21 | 5 | 160 | 10 | 1.4 | 0.50 |
| Greedy dirtiest-first | 1122.81 ± 23.80 | 7422 | 593 | 330 | 4303 | 220 | 19.7 | 0.27 |
| Threshold heuristic | 1084.94 ± 26.26 | 7607 | 779 | 793 | 6792 | 694 | 39.2 | 0.18 |
| Fixed schedule | 1123.36 ± 30.20 | 7157 | 329 | 130 | 1249 | 100 | 6.0 | 0.39 |
| Random | 1098.88 ± 22.65 | 7440 | 611 | 360 | 3835 | 309 | 35.8 | 0.26 |
| Do nothing | 1092.42 ± 43.79 | 6828 | 0 | 0 | 0 | 0 | 0.0 | 0.50 |

Training return (shaped) improved from −166.98 (first 25 episodes) to
−137.52 (last 25); 40.7% of the 972 abstract states were visited.

**Reading the table honestly:**

- RL recovers 307 kWh over do-nothing using 140 L of water — about
  **2.4× less water than greedy** (330 L) for a net value only ~1% lower.
- The **fixed schedule is genuinely hard to beat** here: periodic row sweeps
  are near-optimal when dust accumulates fairly steadily, and it wins by
  $11.92/30 d over RL. Greedy also edges RL out despite its water use,
  because recovered-energy value still outweighs water cost at $0.07/L.
- The threshold heuristic recovers the most energy (779 kWh) and keeps
  panels cleanest, but its 793 L of water and 39 refill trips make it the
  worst net value — a clean illustration that *maximising energy ≠
  maximising net value*.
- **Ablations:** removing water from the state costs ~$8 and 40% more
  refill trips (the agent cannot time refills). Removing eligibility traces
  (λ = 0) collapses learning — the agent barely cleans at all (10 panels),
  showing credit assignment over the multi-day payoff of cleaning is doing
  real work in Q(λ).

![Learning curve](docs/images/learning_curve.png)

![Dust map and robot path](docs/images/dust_map_and_robot_path.png)

*Dust at episode start vs after 30 days under the RL policy (one held-out
seed), with robot stops. Dust stays visibly high: at these prices, sparse
batch cleaning is the economical regime — the robot deliberately does not
keep panels spotless.*

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py            # ~100 s: trains RL + 2 ablations,
                                    # evaluates 8 policies on 40 held-out
                                    # seeds, writes results.json + figures
python run_experiment.py --train-episodes 200 --eval-episodes 10   # quicker
python -m pytest tests -q           # 32 tests
```

## Project structure

```
run_experiment.py                  # entry point: train, evaluate, plot
results.json                       # real metrics from the run above
src/solar_cleaning_rl/
  config.py                        # all simulator parameters (documented)
  weather.py                       # Markov weather + irradiance
  dust.py                          # spatial dust field
  robot.py                         # battery / water / brush wear
  simulator.py                     # env: macro-actions, reward, state, mask
  agent.py                         # Watkins Q(λ), replacing traces, from scratch
  baselines.py                     # fixed / greedy / threshold / random / none
  evaluation.py                    # held-out evaluation + ablations pipeline
  metrics.py                       # episode metrics + aggregation
  plotting.py                      # figures from actual run data
tests/                             # 32 pytest tests
docs/images/                       # generated figures
```

## Limitations

- **Synthetic, physics-lite**: parameters are order-of-magnitude plausible,
  not fitted to any real farm. Conclusions are about the *relative*
  behaviour of controllers in this model, not field performance.
- Macro-actions hide low-level motion planning; travel is Manhattan distance
  with no obstacles, panel-row access constraints or robot failures.
- Tabular state abstraction (972 states) discards spatial detail — e.g. it
  cannot distinguish *where* dust is concentrated beyond the dirtiest row.
  A function-approximation agent (DQN / actor-critic on the full dust map)
  is the natural next step and might close the gap to the fixed schedule.
- Prices are fixed; in reality water/energy prices and storm forecasts
  (the agent sees current weather, not a forecast) would change the optimum.
- Single robot, single 30-day horizon, no panel degradation from abrasive
  dry brushing beyond the wear cost term.

## License

MIT — see [LICENSE](LICENSE).
