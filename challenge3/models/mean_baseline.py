import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so we can import common.py and recommenders.py
from common import run_experiment
from recommenders import MeanBaseline

# Required model 1: Mean-based baseline. Tries global / user / item means and "global + user dev + item dev",
# with and without shrinkage toward the global mean.
run_experiment(
    "Mean Baseline",
    MeanBaseline(strategy="global"),                       # default = the simplest possible baseline
    {"strategy": ["global", "user", "item", "user_item"], "shrinkage": [0, 1, 3, 5, 10, 20]},
    note="Mean-based baseline (required).",
)
