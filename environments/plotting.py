"""
Shared visualization utilities for ReEnLearn notebooks.
All functions accept an optional `ax` parameter for subplot embedding.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_value_function(
    V: np.ndarray,
    rows: int,
    cols: int,
    title: str = "State Value Function V(s)",
    obstacles: Optional[Set[Tuple[int, int]]] = None,
    goal: Optional[Tuple[int, int]] = None,
    ax=None,
) -> None:
    """Heatmap of the value function over the grid."""
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(max(4, cols * 1.2), max(3, rows * 1.2)))

    grid = V.reshape(rows, cols).copy()
    if obstacles:
        for r, c in obstacles:
            grid[r, c] = np.nan

    im = ax.imshow(grid, cmap="RdYlGn", aspect="equal",
                   vmin=np.nanmin(grid), vmax=np.nanmax(grid))
    plt.colorbar(im, ax=ax, shrink=0.8)

    for r in range(rows):
        for c in range(cols):
            if obstacles and (r, c) in obstacles:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="dimgray"))
                ax.text(c, r, "■", ha="center", va="center", fontsize=12, color="white")
            else:
                val = V[r * cols + c]
                ax.text(c, r, f"{val:.1f}", ha="center", va="center",
                        fontsize=9, color="black", fontweight="bold")

    if goal:
        r, c = goal
        ax.add_patch(plt.Rectangle(
            (c - 0.5, r - 0.5), 1, 1,
            fill=False, edgecolor="steelblue", linewidth=3
        ))

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"c{i}" for i in range(cols)])
    ax.set_yticklabels([f"r{i}" for i in range(rows)])
    ax.set_title(title)
    if own_fig:
        plt.tight_layout()
        plt.show()


def plot_policy(
    policy: np.ndarray,
    rows: int,
    cols: int,
    title: str = "Policy π(s)",
    obstacles: Optional[Set[Tuple[int, int]]] = None,
    goal: Optional[Tuple[int, int]] = None,
    ax=None,
) -> None:
    """Arrow grid showing the greedy policy."""
    SYMBOLS = {0: "↑", 1: "→", 2: "↓", 3: "←"}

    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(max(4, cols * 1.2), max(3, rows * 1.2)))

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)  # y-axis: top-down
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"c{i}" for i in range(cols)])
    ax.set_yticklabels([f"r{i}" for i in range(rows)])
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")

    for r in range(rows):
        for c in range(cols):
            cell = (r, c)
            if obstacles and cell in obstacles:
                ax.add_patch(plt.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1, color="dimgray", alpha=0.8
                ))
                ax.text(c, r, "■", ha="center", va="center", fontsize=14, color="white")
            elif goal and cell == goal:
                ax.add_patch(plt.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1, color="lightblue", alpha=0.8
                ))
                ax.text(c, r, "G", ha="center", va="center",
                        fontsize=14, fontweight="bold", color="steelblue")
            else:
                s = r * cols + c
                ax.text(c, r, SYMBOLS[int(policy[s])],
                        ha="center", va="center", fontsize=18)

    ax.set_title(title)
    if own_fig:
        plt.tight_layout()
        plt.show()


def plot_learning_curve(
    episode_rewards: List[float],
    window: int = 10,
    title: str = "Learning Curve",
    ax=None,
) -> None:
    """Smoothed episode return over training."""
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(9, 4))

    rewards = np.array(episode_rewards, dtype=float)
    ax.plot(rewards, alpha=0.25, color="steelblue", linewidth=1)

    if len(rewards) >= window:
        kernel   = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        ax.plot(range(window - 1, len(rewards)), smoothed,
                color="steelblue", linewidth=2,
                label=f"{window}-episode moving avg")
        ax.legend()

    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if own_fig:
        plt.tight_layout()
        plt.show()


def plot_convergence(
    deltas: List[float],
    title: str = "Bellman Error per Sweep",
    ax=None,
) -> None:
    """Max Bellman error Δ per value-function sweep (log scale)."""
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(8, 4))

    ax.semilogy(deltas, marker="o", markersize=4, color="crimson")
    ax.set_xlabel("Sweep")
    ax.set_ylabel("max |ΔV|  (log scale)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if own_fig:
        plt.tight_layout()
        plt.show()


def plot_q_table(
    Q: np.ndarray,
    rows: int,
    cols: int,
    title: str = "max Q(s,·)  —  greedy value estimate",
    obstacles: Optional[Set[Tuple[int, int]]] = None,
    goal: Optional[Tuple[int, int]] = None,
    ax=None,
) -> None:
    """Heatmap of max Q-value per state (a proxy for V*)."""
    V = Q.max(axis=1)
    plot_value_function(V, rows, cols, title=title,
                        obstacles=obstacles, goal=goal, ax=ax)
