"""
nested_cv_final.py  -  honest performance estimate for the final model choice.

Why nested? The model scripts tune settings and report the best CV score, which is slightly optimistic
(we picked the winner on the same folds we report). Here:
  OUTER loop (5 folds, a DIFFERENT split from the tuning folds): the outer validation fold is never used for tuning.
  INNER loop (5 folds inside the outer training part): picks the best settings of each model.
Then each model is scored on the outer fold with the settings the inner loop picked.
Candidates: bias baseline, matrix factorization, item KNN, and the average of matrix factorization + item KNN.
"""
import itertools
import json
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from common import ROOT, load_train, rmse, cv_evaluate, get_cv
from recommenders import BiasBaseline, MatrixFactorization, KNNCollaborativeFilter, AverageEnsemble

GRIDS = {
    "Bias Baseline": (BiasBaseline(), {"reg_user": [3, 5, 10], "reg_item": [3, 5, 10]}),
    "Matrix Factorization": (MatrixFactorization(n_iter=10), {"n_factors": [20, 80], "reg": [0.15, 0.2, 0.3]}),
    "Item KNN": (KNNCollaborativeFilter(mode="item", similarity="raw_cosine"), {"k": [20, 50, 80], "shrinkage": [10, 25]}),
}


def tune(model, grid, data):
    best = (np.inf, None)
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        score = cv_evaluate(clone(model).set_params(**params), data, get_cv())[0]["val_rmse_mean"]
        if score < best[0]:
            best = (score, params)
    return best[1]


if __name__ == "__main__":
    data = load_train()
    outer = KFold(5, shuffle=True, random_state=2026)        # different split than the tuning folds (seed 42)
    names = list(GRIDS) + ["Average (MF + Item KNN)"]
    scores = {n: [] for n in names}
    chosen = {n: [] for n in GRIDS}
    for k, (tr, va) in enumerate(outer.split(data), 1):
        train, valid = data.iloc[tr].reset_index(drop=True), data.iloc[va]
        fitted = {}
        for n, (model, grid) in GRIDS.items():
            params = tune(model, grid, train)
            chosen[n].append(params)
            fitted[n] = clone(model).set_params(**params)
            scores[n].append(rmse(valid.rating, fitted[n].fit(train).predict(valid)))
        ens = AverageEnsemble(models=[clone(fitted["Matrix Factorization"]), clone(fitted["Item KNN"])])
        scores["Average (MF + Item KNN)"].append(rmse(valid.rating, ens.fit(train).predict(valid)))
        print(f"outer fold {k}: " + "  ".join(f"{n[:12]}={scores[n][-1]:.4f}" for n in names), flush=True)

    out = {n: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "folds": [float(x) for x in v]} for n, v in scores.items()}
    base = np.array(scores["Bias Baseline"])
    for n in names:
        d = base - np.array(scores[n])
        out[n]["gain_vs_bias_mean"] = float(d.mean()); out[n]["folds_better_than_bias"] = int((d > 0).sum())
    out["settings_chosen_per_outer_fold"] = chosen
    (ROOT / "results" / "final_model_nested_cv.json").write_text(json.dumps(out, indent=2))
    print("\nNESTED CV (outer-fold RMSE, lower is better)")
    for n in names:
        print(f"  {n:26s} {out[n]['mean']:.4f} +/- {out[n]['std']:.4f}   better than bias baseline in {out[n]['folds_better_than_bias']}/5 folds")
