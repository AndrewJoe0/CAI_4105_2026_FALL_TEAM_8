import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so we can import common.py and recommenders.py
from common import run_experiment
from recommenders import BiasBaseline

# Extra model: regularized global mean + user bias + item bias (a stronger baseline; KNN and MF start from it).
run_experiment(
    "Bias Baseline",
    BiasBaseline(),
    {"reg_user": [1, 3, 5, 10, 20, 40], "reg_item": [1, 3, 5, 10, 20, 40]},
    note="Extra baseline.",
)
