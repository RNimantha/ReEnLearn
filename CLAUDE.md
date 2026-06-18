# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Launch Jupyter
jupyter lab

# Execute a single notebook (smoke test)
jupyter nbconvert --to notebook --execute --inplace 01_introduction/01_rl_fundamentals.ipynb

# Execute all notebooks
for nb in **/*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

## Architecture

```
environments/           ← shared package imported by all notebooks
  gridworld.py          ← GridWorld MDP (custom, transparent to students)
  plotting.py           ← plot_value_function, plot_policy, plot_learning_curve, plot_convergence
01_introduction/        ← MDP theory, Bellman equations, random walk example
02_dynamic_programming/ ← policy eval, policy iteration, value iteration (model required)
03_monte_carlo/         ← MC prediction, on/off-policy MC control (no model)
04_temporal_difference/ ← TD(0), SARSA, Q-Learning (no model, online)
solutions/              ← instructor solution notebooks
```

## Key patterns

- All notebooks import environments via `sys.path.insert(0, '..')` — no install needed.
- All RL algorithm functions are **standalone** (no classes). One function = one algorithm.
- `GridWorld.P[s][a]` exposes `[(prob, next_s, reward, done)]` for DP.
- `GridWorld.reset()` / `.step(action)` for MC and TD sampling.
- State encoding: `s = row * cols + col` (integer). Use `env.encode()` / `env.decode()`.
- CliffWalking is built by patching `GridWorld.P` transitions — see Notebooks 08–09.

## Notebook structure (consistent across all 9 notebooks)

1. Theory — markdown with LaTeX
2. Imports + environment setup
3. Algorithm implementation (standalone function)
4. Experiment + visualisation
5. Exercises (2–3 problems)

## Design constraints

- No RL libraries (Stable-Baselines, RLlib, etc.) — all algorithms are NumPy from scratch.
- Notebooks must execute clean end-to-end with `nbconvert --execute`.
- `environments/` is the only shared module — keep it minimal.
- Each notebook is self-contained enough to copy elsewhere with just the `environments/` folder.
