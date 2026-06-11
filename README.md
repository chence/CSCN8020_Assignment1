# CSCN8020 Assignment 1 - Reinforcement Learning Programming

## Student Information

- Student Name: Ce Chen
- Student ID: 9007166
- GitHub Link: https://github.com/chence/CSCN8020_Assignment1.git

## Summary

This repository contains the complete solution for CSCN8020 Assignment 1. The assignment covers MDP design, manual Value Iteration, 5x5 GridWorld Value Iteration, In-Place Value Iteration, and Off-policy Monte Carlo with Importance Sampling. The implementation uses a Gymnasium-style environment, object-oriented Python classes, logging, Markdown explanations, mathematical derivations, and output tables.

## Repository Structure

```text
CSCN8020_Assignment1/
|
├── README.md
├── .gitignore
├── CSCN8020_Assignment1.ipynb
|
├── src/
│   ├── __init__.py
│   ├── environments.py
│   ├── agents.py
│   ├── policies.py
│   ├── utils.py
│   └── runner.py
|
├── images/
│   └── .gitkeep
|
├── logs/
│   ├── README.md
│   └── sample_execution.log
|
└── requirements.txt
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/chence/CSCN8020_Assignment1.git
cd CSCN8020_Assignment1
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

3. Install requirements:

```bash
pip install -r requirements.txt
```

4. Run the notebook:

```bash
jupyter notebook CSCN8020_Assignment1.ipynb
```

Or run the experiment runner directly:

```bash
python -m src.runner
```

## Assumptions

- Discount factor is set to `gamma = 0.9`.
- For the 5x5 GridWorld, reward is received when entering the next state.
- The terminal goal state is `(4, 4)`.
- The goal state value is set to 0 after termination, while entering the goal gives a reward of +10.
- Monte Carlo uses a random behavior policy and a greedy target policy.
- A maximum episode length is used to avoid infinite episodes.

## Logging

The code generates an execution log at:

```text
logs/assignment_execution.log
```

A small example log file is included as:

```text
logs/sample_execution.log
```
