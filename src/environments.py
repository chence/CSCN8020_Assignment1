
"""
Gymnasium-based GridWorld environments for CSCN8020 Assignment 1.

The class follows the Gymnasium API:
- reset() returns (observation, info)
- step(action) returns (observation, reward, terminated, truncated, info)

Observation is encoded as a single integer:
    state_id = row * size + col

Action mapping follows the course Lecture 3 style:
    0 = Right
    1 = Left
    2 = Down
    3 = Up
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces


State = Tuple[int, int]


@dataclass(frozen=True)
class StepResult:
    next_state: State
    reward: float
    terminated: bool
    truncated: bool = False


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    ACTIONS: Dict[int, State] = {
        0: (0, 1),    # Right
        1: (0, -1),   # Left
        2: (1, 0),    # Down
        3: (-1, 0),   # Up
    }

    ACTION_NAMES: Dict[int, str] = {
        0: "Right",
        1: "Left",
        2: "Down",
        3: "Up",
    }

    ACTION_SYMBOLS: Dict[int, str] = {
        0: "→",
        1: "←",
        2: "↓",
        3: "↑",
    }

    def __init__(
        self,
        size: int,
        start_state: State = (0, 0),
        terminal_state: Optional[State] = None,
        grey_states: Optional[Iterable[State]] = None,
        reward_grid: Optional[np.ndarray] = None,
        default_reward: float = -1.0,
        terminal_reward: float = 10.0,
        grey_reward: float = -5.0,
        reward_mode: str = "next_state",
        max_steps: int = 100,
    ):
        super().__init__()

        if reward_mode not in {"next_state", "current_state"}:
            raise ValueError("reward_mode must be either 'next_state' or 'current_state'.")

        self.size = size
        self.start_state = start_state
        self.terminal_state = terminal_state
        self.grey_states = set(grey_states or [])
        self.default_reward = default_reward
        self.terminal_reward = terminal_reward
        self.grey_reward = grey_reward
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.current_step = 0

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Discrete(size * size)

        if reward_grid is not None:
            self.reward_grid = np.array(reward_grid, dtype=float)
        else:
            self.reward_grid = np.ones((size, size), dtype=float) * default_reward
            for state in self.grey_states:
                self.reward_grid[state] = grey_reward
            if terminal_state is not None:
                self.reward_grid[terminal_state] = terminal_reward

        self.state = self.start_state

    def encode(self, state: State) -> int:
        row, col = state
        return row * self.size + col

    def decode(self, state_id: int) -> State:
        return divmod(int(state_id), self.size)

    def all_states(self):
        return [(row, col) for row in range(self.size) for col in range(self.size)]

    def is_valid_state(self, state: State) -> bool:
        row, col = state
        return 0 <= row < self.size and 0 <= col < self.size

    def is_terminal_state(self, state: State) -> bool:
        return self.terminal_state is not None and state == self.terminal_state

    def get_reward(self, state: State) -> float:
        return float(self.reward_grid[state])

    def transition_from_state(self, state: State, action: int) -> StepResult:
        if self.is_terminal_state(state):
            return StepResult(next_state=state, reward=0.0, terminated=True)

        dr, dc = self.ACTIONS[int(action)]
        candidate = (state[0] + dr, state[1] + dc)

        if self.is_valid_state(candidate):
            next_state = candidate
        else:
            next_state = state

        reward_state = next_state if self.reward_mode == "next_state" else state
        reward = self.get_reward(reward_state)
        terminated = self.is_terminal_state(next_state)
        return StepResult(next_state=next_state, reward=reward, terminated=terminated)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.start_state
        self.current_step = 0
        return self.encode(self.state), {"state": self.state}

    def step(self, action: int):
        result = self.transition_from_state(self.state, int(action))
        self.state = result.next_state
        self.current_step += 1

        truncated = self.current_step >= self.max_steps and not result.terminated
        info = {"state": self.state}
        return self.encode(self.state), result.reward, result.terminated, truncated, info

    def render(self):
        lines = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                state = (r, c)
                if state == self.state:
                    row.append("A")
                elif self.is_terminal_state(state):
                    row.append("G")
                elif state in self.grey_states:
                    row.append("X")
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)


def make_problem2_env() -> GridWorldEnv:
    rewards = np.array([
        [5, 10],
        [1, 2],
    ], dtype=float)

    return GridWorldEnv(
        size=2,
        start_state=(0, 0),
        terminal_state=None,
        reward_grid=rewards,
        reward_mode="current_state",
        max_steps=20,
    )


def make_problem3_env(gamma: float = 0.9) -> GridWorldEnv:
    # gamma is accepted for convenience when constructing experiments.
    # It is used by agents rather than by the environment.
    _ = gamma
    return GridWorldEnv(
        size=5,
        start_state=(0, 0),
        terminal_state=(4, 4),
        grey_states={(2, 2), (3, 0), (0, 4)},
        default_reward=-1.0,
        terminal_reward=10.0,
        grey_reward=-5.0,
        reward_mode="next_state",
        max_steps=100,
    )
