import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so we can import common.py and recommenders.py
from common import run_experiment
from recommenders import MatrixFactorization

# Required model 4: Matrix factorization (ALS on observed ratings only). Tunes latent factors and regularization.
run_experiment(
    "Matrix Factorization",
    MatrixFactorization(),
    {"n_factors": [5, 10, 20, 40, 80], "reg": [0.1, 0.2, 0.3, 0.5, 1.0, 2.0], "n_iter": [10, 20]},
    note="Matrix factorization (required).",
)
