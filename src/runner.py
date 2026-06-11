
"""
Experiment runner for CSCN8020 Assignment 1.
"""

from __future__ import annotations

import pandas as pd

from .agents import InPlaceValueIterationAgent, OffPolicyMonteCarloAgent, ValueIterationAgent
from .environments import make_problem3_env
from .utils import policy_table, setup_logger, value_table


class ExperimentRunner:
    def __init__(self, gamma: float = 0.9, theta: float = 1e-6, mc_episodes: int = 50000):
        self.gamma = gamma
        self.theta = theta
        self.mc_episodes = mc_episodes
        self.logger = setup_logger()

    def run_problem3_and_4(self):
        env = make_problem3_env(gamma=self.gamma)

        standard_agent = ValueIterationAgent(env, gamma=self.gamma, theta=self.theta, logger=self.logger)
        V_standard = standard_agent.run()
        policy_standard = standard_agent.extract_policy()

        inplace_agent = InPlaceValueIterationAgent(env, gamma=self.gamma, theta=self.theta, logger=self.logger)
        V_inplace = inplace_agent.run()
        policy_inplace = inplace_agent.extract_policy()

        mc_agent = OffPolicyMonteCarloAgent(env, gamma=self.gamma, num_episodes=self.mc_episodes, logger=self.logger)
        mc_agent.run()
        V_mc = mc_agent.value_function_matrix()
        policy_mc = mc_agent.policy_dict()

        comparison = pd.DataFrame({
            "Method": ["Standard Value Iteration", "In-Place Value Iteration", "Off-policy Monte Carlo"],
            "Iterations / Episodes": [standard_agent.iterations, inplace_agent.iterations, mc_agent.num_episodes],
            "Optimization Time (seconds)": [
                round(standard_agent.optimization_time, 6),
                round(inplace_agent.optimization_time, 6),
                round(mc_agent.optimization_time, 6),
            ],
            "Model Required": ["Yes", "Yes", "No"],
        })

        return {
            "V_standard": value_table(V_standard),
            "policy_standard": policy_table(policy_standard, env),
            "V_inplace": value_table(V_inplace),
            "policy_inplace": policy_table(policy_inplace, env),
            "V_mc": value_table(V_mc),
            "policy_mc": policy_table(policy_mc, env),
            "comparison": comparison,
        }


if __name__ == "__main__":
    runner = ExperimentRunner()
    results = runner.run_problem3_and_4()
    for name, table in results.items():
        print(f"\n{name}")
        print(table)
