
"""
Policy helpers for CSCN8020 Assignment 1.
"""

from __future__ import annotations

import numpy as np


class RandomPolicy:
    def __init__(self, num_actions: int, seed: int | None = None):
        self.num_actions = num_actions
        self.rng = np.random.default_rng(seed)

    def action_probabilities(self, state: int) -> np.ndarray:
        _ = state
        return np.ones(self.num_actions) / self.num_actions

    def sample_action(self, state: int) -> int:
        probs = self.action_probabilities(state)
        return int(self.rng.choice(np.arange(self.num_actions), p=probs))


class GreedyPolicy:
    def __init__(self, q_values: np.ndarray):
        self.q_values = q_values

    def action(self, state: int) -> int:
        return int(np.argmax(self.q_values[state]))

    def action_probabilities(self, state: int) -> np.ndarray:
        probs = np.zeros(self.q_values.shape[1])
        probs[self.action(state)] = 1.0
        return probs
