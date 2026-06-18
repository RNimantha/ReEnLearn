# ReEnLearn — Reinforcement Learning from Scratch

An educational RL codebase for advanced undergrad / graduate students.
Every algorithm is implemented with NumPy — no RL libraries, no black boxes.

## Curriculum

| # | Notebook | Topic |
|---|----------|-------|
| 01 | `01_introduction/01_rl_fundamentals.ipynb` | MDP, return, Bellman equations |
| 02 | `02_dynamic_programming/02_policy_evaluation.ipynb` | Iterative policy evaluation |
| 03 | `02_dynamic_programming/03_policy_iteration.ipynb` | Policy improvement theorem |
| 04 | `02_dynamic_programming/04_value_iteration.ipynb` | Bellman optimality, VI vs PI |
| 05 | `03_monte_carlo/05_mc_prediction.ipynb` | First-visit / every-visit MC |
| 06 | `03_monte_carlo/06_mc_control.ipynb` | ε-greedy GLIE, importance sampling |
| 07 | `04_temporal_difference/07_td0_prediction.ipynb` | TD error, bias-variance tradeoff |
| 08 | `04_temporal_difference/08_sarsa.ipynb` | On-policy TD control |
| 09 | `04_temporal_difference/09_qlearning.ipynb` | Off-policy TD control, SARSA vs QL |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## `environments/` package

| File | Purpose |
|------|---------|
| `gridworld.py` | Custom `GridWorld` MDP with optional stochasticity |
| `plotting.py` | `plot_value_function`, `plot_policy`, `plot_learning_curve`, `plot_convergence` |

The `GridWorld` class exposes `env.P[s][a]` — the full transition model — for DP algorithms,
and the standard `reset()` / `step(action)` interface for MC and TD.

## Key design decisions

- All algorithm functions are **standalone** — one function per algorithm, no inheritance.
  Students can copy a single function and run it anywhere.
- `environments/` is the only shared dependency across notebooks.
- Notebooks import via `sys.path.insert(0, '..')` — no install step required.
