"""Figures generated from actual run data (no illustrative fake data)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import moving_average  # noqa: E402


def plot_dust_maps(demo: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in (
            (axes[0], "initial_dust", "Dust at episode start"),
            (axes[1], "final_dust", "Dust after 30 days (RL policy)")):
        img = ax.imshow(demo[key], vmin=0, vmax=1, cmap="YlOrBr")
        ax.set_title(title)
        ax.set_xlabel("Panel column")
        fig.colorbar(img, ax=ax, shrink=0.85, label="Dust level")
    axes[0].set_ylabel("Panel row (0 = windward)")
    path = [(r, c) for r, c in demo["path"] if r >= 0]
    if path:
        rows, cols = zip(*path)
        axes[1].plot(cols, rows, color="tab:blue", lw=0.8, alpha=0.6,
                     marker="o", ms=2, label="Robot stops")
        axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_learning_curve(returns: list[float], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(returns, color="0.75", lw=0.7, label="Episode return")
    smoothed = moving_average(returns, window=25)
    ax.plot(range(24, 24 + len(smoothed)), smoothed, color="tab:blue",
            lw=2, label="25-episode moving average")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Shaped return: -(dust-loss value + costs), USD")
    ax.set_title("Q(lambda) training curve (synthetic simulation)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_policy_comparison(policies: dict, out: Path) -> Path:
    order = ["rl_q_lambda", "ablation_no_water_state", "ablation_q_lambda0",
             "greedy_dirtiest", "threshold_heuristic", "fixed_schedule",
             "random", "do_nothing"]
    labels = [name.replace("_", "\n") for name in order]
    net_value = [policies[n]["mean"]["net_value_usd"] for n in order]
    net_std = [policies[n]["std"]["net_value_usd"] for n in order]
    water = [policies[n]["mean"]["water_used_l"] for n in order]
    recovered = [policies[n]["net_energy_recovered_kwh"] for n in order]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    axes[0].bar(labels, net_value, yerr=net_std, capsize=3, color="tab:green")
    axes[0].set_title("Net value per 30 days (USD)")
    axes[1].bar(labels, recovered, color="tab:orange")
    axes[1].set_title("Net energy recovered vs do-nothing (kWh)")
    axes[2].bar(labels, water, color="tab:blue")
    axes[2].set_title("Water used per 30 days (L)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7, rotation=0)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Held-out weather seeds, mean over evaluation episodes "
                 "(synthetic simulation)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_all_figures(experiment: dict, images_dir: Path) -> list[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    demo = experiment["_artefacts"]["demo"]
    return [
        plot_dust_maps(demo, images_dir / "dust_map_and_robot_path.png"),
        plot_learning_curve(experiment["training"]["episode_returns"],
                            images_dir / "learning_curve.png"),
        plot_policy_comparison(experiment["policies"],
                               images_dir / "policy_comparison.png"),
    ]
