"""
make_predictions.py  -  FINAL STEP. Fits the chosen model on ALL training ratings and predicts the test set.
Writes predictions.csv with exactly the columns ID and rating (not rounded, clipped to [1, 5]).
Usage:  python make_predictions.py            (reads results/final_model.json written by the notebook)
"""
import json
import pandas as pd
from common import ROOT, load_train, load_test, RATING_MIN, RATING_MAX
from recommenders import MeanBaseline, BiasBaseline, KNNCollaborativeFilter, MatrixFactorization

CLASSES = {"MeanBaseline": MeanBaseline, "BiasBaseline": BiasBaseline,
           "KNNCollaborativeFilter": KNNCollaborativeFilter, "MatrixFactorization": MatrixFactorization}

spec = json.loads((ROOT / "results" / "final_model.json").read_text())
model = CLASSES[spec["class"]](**spec["params"]).fit(load_train())          # all 7,500 training ratings
test = load_test()
pred = model.predict(test)
out = pd.DataFrame({"ID": test["ID"], "rating": pred})

assert len(out) == 2500 and out["ID"].is_unique and out["rating"].notna().all()
assert out["rating"].between(RATING_MIN, RATING_MAX).all()
assert set(out["ID"]) == set(test["ID"])
out.to_csv(ROOT / "predictions.csv", index=False)
print(f"predictions.csv written: {len(out)} rows, rating range {out.rating.min():.3f} - {out.rating.max():.3f}")
