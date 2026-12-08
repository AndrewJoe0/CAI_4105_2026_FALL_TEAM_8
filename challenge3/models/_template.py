import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so we can import common.py and recommenders.py
from common import run_experiment
# TEMPLATE for an extra model (copy this file, rename it, edit the 3 marked lines).
from recommenders import KNNCollaborativeFilter            # <-- 1. import your model class

run_experiment(
    "My New Model",                                        # <-- 2. a unique name (it becomes results/my_new_model.json)
    KNNCollaborativeFilter(mode="item"),                   # <-- 3. the model with default settings
    {"k": [10, 20, 40]},                                   #        and the settings to try
    note="what is different about it",
)
