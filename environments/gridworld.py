"""
GridWorld Environment
=====================
A transparent, customizable grid MDP for teaching RL algorithms.

Coordinate system:  (0,0) is top-left, row increases downward.
State encoding:     integer  s = row * cols + col
Action space:       0=up  1=right  2=down  3=left
Transition model:   P[s][a] = [(prob, next_s, reward, done), ...]
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np


class GridWorld:
    """
    Grid world MDP with optional stochastic transitions.

    Parameters
    ----------
    rows, cols  : grid dimensions
    start       : (row, col) starting cell
    goal        : (row, col) terminal cell (episode ends here)
    obstacles   : set of (row, col) impassable walls
    slip_prob   : probability mass redirected to perpendicular directions
                  (split equally: slip_prob/2 to each lateral action)
    step_reward : reward on every non-terminal transition
    goal_reward : reward for reaching goal
    """

    _DELTAS: Dict[int, Tuple[int, int]] = {
        0: (-1, 0),  # up
        1: (0,  1),  # right
        2: (1,  0),  # down
        3: (0, -1),  # left
    }
    ACTION_SYMBOLS: Dict[int, str] = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    ACTION_NAMES:   Dict[int, str] = {0: "up", 1: "right", 2: "down", 3: "left"}

    def __init__(
        self,
        rows: int = 4,
        cols: int = 4,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (3, 3),
        obstacles: Optional[Set[Tuple[int, int]]] = None,
        slip_prob: float = 0.0,
        step_reward: float = -1.0,
        goal_reward: float = 0.0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.obstacles: Set[Tuple[int, int]] = set(obstacles) if obstacles else set()
        self.slip_prob = slip_prob
        self.step_reward = step_reward
        self.goal_reward = goal_reward

        self.n_states  = rows * cols
        self.n_actions = 4
        self._state: Optional[Tuple[int, int]] = None

        # Full model: P[s][a] = [(prob, s', r, done), ...]
        self.P = self._build_transitions()

    # ------------------------------------------------------------------
    # Encoding helpers
    # ------------------------------------------------------------------

    def encode(self, state: Tuple[int, int]) -> int:
        """(row, col) → integer index."""
        return state[0] * self.cols + state[1]

    def decode(self, idx: int) -> Tuple[int, int]:
        """Integer index → (row, col)."""
        return (idx // self.cols, idx % self.cols)

    # ------------------------------------------------------------------
    # Transition model (called once at construction)
    # ------------------------------------------------------------------

    def _is_valid(self, cell: Tuple[int, int]) -> bool:
        r, c = cell
        return (
            0 <= r < self.rows
            and 0 <= c < self.cols
            and cell not in self.obstacles
        )

    def _try_move(self, state: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Attempt move; stay in place if the result is out-of-bounds or a wall."""
        dr, dc = self._DELTAS[action]
        candidate = (state[0] + dr, state[1] + dc)
        return candidate if self._is_valid(candidate) else state

    def _build_transitions(self) -> Dict:
        P: Dict[int, Dict[int, List]] = {}
        for s in range(self.n_states):
            P[s] = {}
            state = self.decode(s)
            for a in range(self.n_actions):
                P[s][a] = self._transitions_for(state, a)
        return P

    def _transitions_for(
        self, state: Tuple[int, int], action: int
    ) -> List[Tuple[float, int, float, bool]]:
        """Return list of (probability, next_state_idx, reward, done)."""
        # Terminal / wall states: absorbing self-loop
        if state == self.goal:
            return [(1.0, self.encode(state), 0.0, True)]
        if state in self.obstacles:
            return [(1.0, self.encode(state), 0.0, False)]

        # Distribute probability mass across intended + lateral actions
        lateral = [(action + 1) % 4, (action - 1) % 4]
        action_probs: Dict[int, float] = {action: 1.0 - self.slip_prob}
        for lat in lateral:
            action_probs[lat] = action_probs.get(lat, 0.0) + self.slip_prob / 2

        # Aggregate by destination (multiple actions can hit same wall and stay)
        prob_by_dest: Dict[int, float] = {}
        for act, prob in action_probs.items():
            if prob == 0.0:
                continue
            dest = self._try_move(state, act)
            idx = self.encode(dest)
            prob_by_dest[idx] = prob_by_dest.get(idx, 0.0) + prob

        transitions = []
        for next_idx, prob in prob_by_dest.items():
            dest = self.decode(next_idx)
            done = dest == self.goal
            reward = self.goal_reward if done else self.step_reward
            transitions.append((prob, next_idx, reward, done))

        return transitions

    # ------------------------------------------------------------------
    # Gymnasium-compatible interface
    # ------------------------------------------------------------------

    def reset(self) -> int:
        """Reset agent to start; return state index."""
        self._state = self.start
        return self.encode(self._state)

    def step(self, action: int) -> Tuple[int, float, bool, dict]:
        """
        Execute action in current state.

        Returns
        -------
        next_state : int
        reward     : float
        done       : bool
        info       : dict
        """
        assert self._state is not None, "Call reset() before step()."
        s = self.encode(self._state)
        transitions = self.P[s][action]

        probs      = [t[0] for t in transitions]
        next_idxs  = [t[1] for t in transitions]
        rewards    = [t[2] for t in transitions]
        dones      = [t[3] for t in transitions]

        chosen = int(np.random.choice(len(transitions), p=probs))
        next_idx = next_idxs[chosen]
        reward   = rewards[chosen]
        done     = dones[chosen]

        self._state = self.decode(next_idx)
        return next_idx, reward, done, {}

    def render(self) -> None:
        """Print ASCII representation of current grid state."""
        symbols = {self.goal: "G", self.start: "S"}
        for obs in self.obstacles:
            symbols[obs] = "#"

        print("-" * (self.cols * 2 + 1))
        for r in range(self.rows):
            row = "|"
            for c in range(self.cols):
                cell = (r, c)
                if self._state and cell == self._state:
                    row += "A|"
                elif cell in symbols:
                    row += symbols[cell] + "|"
                else:
                    row += " |"
            print(row)
        print("-" * (self.cols * 2 + 1))
