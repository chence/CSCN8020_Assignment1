
"""
Reinforcement Learning agents for CSCN8020 Assignment 1.

The Value Iteration update maps to the Bellman optimality update:
    V(s) <- max_a sum_{s',r} p(s',r|s,a) [r + gamma V(s')]

The Off-policy Monte Carlo implementation follows the weighted
importance-sampling control structure in Sutton & Barto.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from .policies import RandomPolicy


class ValueIterationAgent:
    def __init__(self, env, gamma: float = 0.9, theta: float = 1e-6, max_iterations: int = 1000, logger=None):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.logger = logger
        self.V = np.zeros((env.size, env.size), dtype=float)
        self.iterations = 0
        self.optimization_time = 0.0

    def bellman_best_action_value(self, state: Tuple[int, int], V_source: np.ndarray) -> Tuple[float, int]:
        best_value = -float("inf")
        best_action = 0

        for action in range(self.env.action_space.n):
            result = self.env.transition_from_state(state, action)
            nr, nc = result.next_state

            if result.terminated:
                value = result.reward
            else:
                value = result.reward + self.gamma * V_source[nr, nc]

            if value > best_value:
                best_value = value
                best_action = action

        return best_value, best_action

    def run(self) -> np.ndarray:
        start = time.perf_counter()
        if self.logger:
            self.logger.info("Standard Value Iteration started | gamma=%s theta=%s", self.gamma, self.theta)

        for iteration in range(1, self.max_iterations + 1):
            delta = 0.0
            new_V = self.V.copy()

            for state in self.env.all_states():
                if self.env.is_terminal_state(state):
                    new_V[state] = 0.0
                    continue

                best_value, _ = self.bellman_best_action_value(state, self.V)
                delta = max(delta, abs(best_value - self.V[state]))
                new_V[state] = best_value

            self.V = new_V
            self.iterations = iteration

            if self.logger and (iteration <= 5 or iteration % 10 == 0):
                self.logger.info("VI iteration=%d delta=%.8f", iteration, delta)

            if delta < self.theta:
                break

        self.optimization_time = time.perf_counter() - start
        if self.logger:
            self.logger.info("Standard Value Iteration finished | iterations=%d time=%.6f", self.iterations, self.optimization_time)

        return self.V

    def extract_policy(self) -> Dict[Tuple[int, int], int | str]:
        policy: Dict[Tuple[int, int], int | str] = {}
        for state in self.env.all_states():
            if self.env.is_terminal_state(state):
                policy[state] = "G"
            else:
                _, best_action = self.bellman_best_action_value(state, self.V)
                policy[state] = best_action
        return policy


class InPlaceValueIterationAgent(ValueIterationAgent):
    def run(self) -> np.ndarray:
        start = time.perf_counter()
        if self.logger:
            self.logger.info("In-Place Value Iteration started | gamma=%s theta=%s", self.gamma, self.theta)

        for iteration in range(1, self.max_iterations + 1):
            delta = 0.0

            for state in self.env.all_states():
                if self.env.is_terminal_state(state):
                    self.V[state] = 0.0
                    continue

                old_value = self.V[state]
                best_value, _ = self.bellman_best_action_value(state, self.V)
                self.V[state] = best_value
                delta = max(delta, abs(best_value - old_value))

            self.iterations = iteration

            if self.logger and (iteration <= 5 or iteration % 10 == 0):
                self.logger.info("In-place VI iteration=%d delta=%.8f", iteration, delta)

            if delta < self.theta:
                break

        self.optimization_time = time.perf_counter() - start
        if self.logger:
            self.logger.info("In-Place Value Iteration finished | iterations=%d time=%.6f", self.iterations, self.optimization_time)

        return self.V


class OffPolicyMonteCarloAgent:
    def __init__(
        self,
        env,
        gamma: float = 0.9,
        num_episodes: int = 50000,
        seed: int = 42,
        max_steps_per_episode: int = 100,
        logger=None,
    ):
        self.env = env
        self.gamma = gamma
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.logger = logger
        self.rng = np.random.default_rng(seed)

        self.num_states = env.observation_space.n
        self.num_actions = env.action_space.n
        self.Q = np.zeros((self.num_states, self.num_actions), dtype=float)
        self.C = np.zeros((self.num_states, self.num_actions), dtype=float)
        self.pi = np.zeros(self.num_states, dtype=int)

        self.behavior_policy = RandomPolicy(self.num_actions, seed=seed)
        self.optimization_time = 0.0

    def generate_episode(self) -> Tuple[List[int], List[int], List[float]]:
        states: List[int] = []
        actions: List[int] = []
        rewards: List[float] = []

        state, _ = self.env.reset()
        terminated = False
        truncated = False
        steps = 0

        while not (terminated or truncated) and steps < self.max_steps_per_episode:
            action = self.behavior_policy.sample_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(float(reward))

            state = next_state
            steps += 1

        return states, actions, rewards

    def update_greedy_policy(self):
        for state in range(self.num_states):
            self.pi[state] = int(np.argmax(self.Q[state]))

    def run(self):
        start = time.perf_counter()
        if self.logger:
            self.logger.info(
                "Off-policy Monte Carlo started | gamma=%s episodes=%s",
                self.gamma,
                self.num_episodes,
            )

        for episode_num in range(1, self.num_episodes + 1):
            states, actions, rewards = self.generate_episode()
            G = 0.0
            W = 1.0

            for t in range(len(states) - 1, -1, -1):
                state = states[t]
                action = actions[t]
                reward = rewards[t]

                G = self.gamma * G + reward
                self.C[state, action] += W

                if self.C[state, action] != 0:
                    self.Q[state, action] += (W / self.C[state, action]) * (G - self.Q[state, action])

                self.update_greedy_policy()

                if action != self.pi[state]:
                    break

                behavior_prob = 1.0 / self.num_actions
                W = W / behavior_prob

            if self.logger and (episode_num <= 5 or episode_num % 10000 == 0):
                self.logger.info("MC episode=%d length=%d", episode_num, len(states))

        self.optimization_time = time.perf_counter() - start
        if self.logger:
            self.logger.info("Off-policy Monte Carlo finished | episodes=%d time=%.6f", self.num_episodes, self.optimization_time)

        return self.Q, self.pi

    def value_function_matrix(self) -> np.ndarray:
        values = np.max(self.Q, axis=1)
        terminal_id = self.env.encode(self.env.terminal_state)
        values[terminal_id] = 0.0
        return values.reshape(self.env.size, self.env.size)

    def policy_dict(self) -> Dict[Tuple[int, int], int | str]:
        policy: Dict[Tuple[int, int], int | str] = {}
        for state_id in range(self.num_states):
            state = self.env.decode(state_id)
            if self.env.is_terminal_state(state):
                policy[state] = "G"
            else:
                policy[state] = int(self.pi[state_id])
        return policy
