#!/usr/bin/env python3
"""Train the RL cleaning-robot controller and evaluate vs baselines.

Usage:
    python run_experiment.py [--train-episodes 900] [--eval-episodes 40]

Writes results.json and docs/images/*.png from the actual run.
All data is synthetic (physics-lite simulation; see README).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from solar_cleaning_rl.evaluation import run_experiment  # noqa: E402
from solar_cleaning_rl.plotting import save_all_figures  # noqa: E402

ROOT = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=900)
    parser.add_argument("--eval-episodes", type=int, default=40)
    args = parser.parse_args()

    experiment = run_experiment(train_episodes=args.train_episodes,
                                eval_episodes=args.eval_episodes)
    figures = save_all_figures(experiment, ROOT / "docs" / "images")

    serialisable = {k: v for k, v in experiment.items()
                    if not k.startswith("_")}
    (ROOT / "results.json").write_text(json.dumps(serialisable, indent=2))

    print(f"{'policy':28s} {'net USD':>9s} {'energy kWh':>11s} "
          f"{'recovered':>10s} {'water L':>8s} {'dist m':>8s} "
          f"{'cleaned':>8s}")
    for name, agg in experiment["policies"].items():
        m = agg["mean"]
        print(f"{name:28s} {m['net_value_usd']:9.2f} {m['energy_kwh']:11.1f} "
              f"{agg['net_energy_recovered_kwh']:10.1f} "
              f"{m['water_used_l']:8.1f} {m['distance_m']:8.0f} "
              f"{m['panels_cleaned']:8.0f}")
    print(f"\nTraining return: first-25 mean "
          f"{experiment['training']['return_first_25_mean']:.2f} -> "
          f"last-25 mean {experiment['training']['return_last_25_mean']:.2f}")
    print(f"Runtime {experiment['runtime_seconds']:.1f}s; "
          f"wrote results.json and {[str(f) for f in figures]}")


if __name__ == "__main__":
    main()
