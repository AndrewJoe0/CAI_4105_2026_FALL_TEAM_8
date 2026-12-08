"""
common.py  -  shared code for Challenge 3 (predict the rating a user gives an item, metric = RMSE).

EVERY model uses this file, so all models are compared in exactly the same way:
  * same data loading
  * same 5-fold cross-validation over the RATINGS (the same folds for every model)
  * same metric (RMSE) and the same clipping of predictions to the valid range 1..5

NO LEAKAGE: for each fold, a model is fitted ONLY on that fold's training ratings.
The user-item matrix, the similarities, the averages and the latent factors are all built
inside `model.fit(train_ratings)`, so a validation rating is never used to build them.
The test set is only used by `load_test()` at the very end.
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OOF_DIR = RESULTS_DIR / "oof"

RANDOM_STATE = 42
N_SPLITS = 5
RATING_MIN, RATING_MAX = 1.0, 5.0
TARGET = "rating"


# --------------------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------------------
def load_train():
    """Training ratings: columns ID, user_id, item_id, rating."""
    return pd.read_csv(DATA_DIR / "challenge3_train.csv")


def load_test():
    """Test pairs: columns ID, user_id, item_id (no rating)."""
    return pd.read_csv(DATA_DIR / "challenge3_test.csv")


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# --------------------------------------------------------------------------------------
# 2. Recommender base class: fit(ratings) -> predict(pairs)
# --------------------------------------------------------------------------------------
class Recommender(BaseEstimator):
    """
    Every recommender in this project has two methods:
        fit(ratings_df)    ratings_df has columns user_id, item_id, rating (ONLY the training ratings)
        predict(pairs_df)  pairs_df has columns user_id, item_id; returns one rating per row
    Predictions are always clipped to [1, 5] and never rounded.
    Subclasses implement `_fit` and `_predict_raw`.
    """

    def fit(self, ratings):
        ratings = ratings.reset_index(drop=True)
        self.users_ = pd.Index(np.sort(ratings["user_id"].unique()))
        self.items_ = pd.Index(np.sort(ratings["item_id"].unique()))
        self.u_idx_ = self.users_.get_indexer(ratings["user_id"])
        self.i_idx_ = self.items_.get_indexer(ratings["item_id"])
        self.r_ = ratings["rating"].to_numpy(float)
        self.mu_ = float(self.r_.mean())
        self._fit()
        return self

    def predict(self, pairs):
        u = self.users_.get_indexer(pairs["user_id"])      # -1 = user never seen in training
        i = self.items_.get_indexer(pairs["item_id"])      # -1 = item never seen in training
        return np.clip(self._predict_raw(u, i), RATING_MIN, RATING_MAX)

    # to be implemented by subclasses
    def _fit(self):
        raise NotImplementedError

    def _predict_raw(self, u, i):
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# 3. Validation: 5-fold cross-validation over the ratings, same folds for every model
# --------------------------------------------------------------------------------------
def get_cv():
    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def cv_evaluate(model, ratings, cv=None):
    """
    Fit a fresh copy of `model` on each training fold and score it on the held-out fold.
    train_rmse next to val_rmse shows over/underfitting (big gap = overfitting).
    Returns (metrics dict, out-of-fold predictions).
    """
    cv = cv or get_cv()
    oof = np.zeros(len(ratings))
    val, train = [], []
    for tr, va in cv.split(ratings):
        m = clone(model).fit(ratings.iloc[tr])
        oof[va] = m.predict(ratings.iloc[va])
        val.append(rmse(ratings["rating"].iloc[va], oof[va]))
        train.append(rmse(ratings["rating"].iloc[tr], m.predict(ratings.iloc[tr])))
    out = {"val_rmse_mean": float(np.mean(val)), "val_rmse_std": float(np.std(val, ddof=1)),
           "train_rmse_mean": float(np.mean(train)), "val_rmse_folds": [float(v) for v in val],
           "oof_rmse": rmse(ratings["rating"], oof)}
    return out, oof


# --------------------------------------------------------------------------------------
# 4. One call per model: default settings -> grid search -> best -> save results
# --------------------------------------------------------------------------------------
def run_experiment(name, model, param_grid, note=""):
    """
    name        label for the results table, e.g. "Item-based KNN"
    model       an UNFITTED recommender with default settings (the baseline)
    param_grid  dict {parameter: [values]} (every combination is tried, all with the SAME folds)
    Saves results/<name>.json and the out-of-fold predictions of the best setting.
    """
    ratings = load_train()
    cv = get_cv()
    slug = name.lower().replace(" ", "_").replace("-", "_")
    t0 = time.time()

    base, _ = cv_evaluate(model, ratings, cv)
    print(f"[{name}] default settings: validation RMSE = {base['val_rmse_mean']:.4f} "
          f"+/- {base['val_rmse_std']:.4f}   (train RMSE {base['train_rmse_mean']:.4f})", flush=True)

    keys = list(param_grid)
    rows = []
    for values in itertools.product(*(param_grid[k] for k in keys)):
        params = dict(zip(keys, values))
        res, _ = cv_evaluate(clone(model).set_params(**params), ratings, cv)
        rows.append({"params": params, **{k: res[k] for k in ("val_rmse_mean", "val_rmse_std", "train_rmse_mean")}})
    rows.sort(key=lambda r: r["val_rmse_mean"])
    best_params = rows[0]["params"]
    tuned, oof = cv_evaluate(clone(model).set_params(**best_params), ratings, cv)
    print(f"[{name}] {len(rows)} settings tried. Best = {best_params}", flush=True)
    print(f"[{name}] tuned: validation RMSE = {tuned['val_rmse_mean']:.4f} +/- {tuned['val_rmse_std']:.4f}"
          f"   (train RMSE {tuned['train_rmse_mean']:.4f})   {time.time() - t0:.0f}s", flush=True)

    result = {"model": name, "best_params": best_params, "n_settings": len(rows), "baseline": base,
              "tuned": tuned, "grid_top10": rows[:10], "grid_worst": rows[-1], "note": note,
              "seconds": round(time.time() - t0, 1)}
    RESULTS_DIR.mkdir(exist_ok=True)
    OOF_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{slug}.json").write_text(json.dumps(result, indent=2, default=str))
    np.save(OOF_DIR / f"{slug}_tuned.npy", oof)
    return result
