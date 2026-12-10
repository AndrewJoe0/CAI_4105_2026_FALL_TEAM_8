
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import run_experiment
from recommenders import KNNCollaborativeFilter

# Extra model: User-based KNN with minimum similarity thresholds.
# Tests whether filtering out less similar users improves predictions.

run_experiment(
    "User KNN Variant",
    KNNCollaborativeFilter(
        mode="user",
        k=60,
        similarity="raw_cosine",
        shrinkage=0,
        min_similarity=0.0
    ),
    {
        "k": [40, 60, 80, 100],
        "min_similarity": [0.0, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95]
    },
    note="User-based KNN with minimum similarity threshold tuning.",
)
