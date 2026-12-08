import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so we can import common.py and recommenders.py
from common import run_experiment
from recommenders import KNNCollaborativeFilter

# Required model 3: Item-based collaborative filtering (KNN). Tunes number of neighbours and similarity measure.
run_experiment(
    "Item KNN",
    KNNCollaborativeFilter(mode="item"),
    {"k": [10, 20, 50, 80, 120, 199], "similarity": ["cosine", "pearson", "raw_cosine"], "shrinkage": [0, 10, 25, 50, 100]},
    note="Item-based CF (required).",
)
