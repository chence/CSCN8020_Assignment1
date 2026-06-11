
"""
Utility functions for printing tables, logging, and formatting results.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def setup_logger(log_path: str | Path = "logs/assignment_execution.log") -> logging.Logger:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("CSCN8020_Assignment1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def value_table(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        np.round(values, 3),
        index=[f"row {i}" for i in range(values.shape[0])],
        columns=[f"col {j}" for j in range(values.shape[1])],
    )


def policy_table(policy: Dict[Tuple[int, int], int | str], env) -> pd.DataFrame:
    data = []
    for r in range(env.size):
        row = []
        for c in range(env.size):
            state = (r, c)
            action = policy[state]
            if action == "G":
                row.append("G")
            elif action == "X":
                row.append("X")
            else:
                row.append(env.ACTION_SYMBOLS[int(action)])
        data.append(row)

    return pd.DataFrame(
        data,
        index=[f"row {i}" for i in range(env.size)],
        columns=[f"col {j}" for j in range(env.size)],
    )


def matrix_from_state_values(state_values: np.ndarray, size: int) -> np.ndarray:
    return state_values.reshape(size, size)
