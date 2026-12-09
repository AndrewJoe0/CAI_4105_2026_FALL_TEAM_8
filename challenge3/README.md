# Challenge 3 - Recommender system (predict a user's rating of an item)

**Goal:** predict the `rating` (1-5) a user gives an item. **Metric:** RMSE (lower is better).
**Data:** `data/challenge3_train.csv` (7,500 ratings) and `data/challenge3_test.csv` (2,500 user-item pairs, no rating). 200 users x 200 items.

## Final result
| | |
|---|---|
| **Final model** | Average of **Matrix Factorization** (80 latent factors, reg 0.2) and **Item-based KNN** (raw cosine, k = 50, shrinkage 25) |
| **Validation RMSE (5-fold CV over ratings)** | **0.891** (+/- 0.023 across folds; train RMSE 0.759) |
| **Nested CV estimate (honest)** | 0.8946 (bias baseline 0.8967, global mean about 0.9985) |
| **Output** | `predictions.csv` - 2,500 rows, columns `ID`, `rating`; decimals between 1 and 5, not rounded |

The gains over a simple "global mean + user bias + item bias" baseline are small (about 0.002-0.005 RMSE, smaller than the fold-to-fold noise of about 0.02). The data is mostly *how generous a user is + how popular an item is + noise*, so we say this plainly rather than overstate the improvement.

## Approach
1. **EDA** (`eda.py`, notebook section 1): 81.25% of the user-item matrix is empty; ratings are skewed high (mean 3.92, 71% are 4 or 5); users rate 13-80 items, items receive 23-67 ratings; no cold-start users or items in the test set.
2. **Unobserved ratings:** a missing rating means "not rated yet", never "rated 0". All models use only observed ratings (a mask marks them). Unseen users/items fall back to the baseline.
3. **Validation (no leakage):** 5-fold cross-validation over the rating rows, identical folds for every model (`common.py`, `random_state=42`). For each fold the user-item matrix, means, similarities and latent factors are built **only from that fold's training ratings** inside `fit()`; validation ratings are only used to compute RMSE. The same strategy is used for comparing, tuning and selecting models. Predictions are clipped to [1, 5] and never rounded.
4. **Tuning:** grid search with the same folds (`models/*.py`). We checked the best settings against the grid edges and widened grids where needed.
5. **Selection:** nested cross-validation (`nested_cv_final.py`) with a different outer split; settings are chosen only on inner folds.
6. **Final predictions:** the chosen model is retrained on all 7,500 training ratings (`make_predictions.py`).

## Models evaluated (5-fold CV validation RMSE, tuned)
| Model | RMSE | Train RMSE | Best settings |
|---|---|---|---|
| Global mean (baseline) | 0.9985 | 0.9987 | - |
| Mean baseline: global + user dev + item dev (required) | 0.9012 | 0.8528 | shrinkage 5 |
| Bias baseline (extra) | 0.8963 | 0.8480 | reg 5 / 5 |
| User-based KNN (required) | 0.8990 | 0.8721 | k = 80, raw cosine |
| Item-based KNN (required) | 0.8985 | 0.8692 | k = 50, raw cosine, shrinkage 25 |
| Matrix factorization (required) | 0.8927 | 0.6591 | 80 factors, reg 0.2 |
| **Average of MF + Item KNN (final)** | **0.8909** | 0.7590 | - |

Tuned: number of neighbours (k), similarity measure (cosine of residuals, Pearson, raw cosine), similarity shrinkage, number of latent factors, regularization.

## Why this final model
* **Validation performance:** best in nested CV and better than the bias baseline in 4 of 5 outer folds.
* **Over/underfitting:** MF alone overfits easily (train RMSE 0.50 vs validation 0.95 with weak regularization); strong regularization fixes most of it. Averaging with the smoother KNN model reduces variance. The baseline/KNN models underfit slightly (small gap, little gain).
* **Complexity and compute:** the whole pipeline fits in seconds on a laptop; the ensemble is more complex than the bias baseline, which is why we report the small gain honestly.
* **Interpretability:** item-KNN is easy to explain ("people who rated similar items rated this item like this"); MF latent factors are harder to interpret.

## How to reproduce
```
conda env create -f environment.yml && conda activate challenge3     # Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2
cd challenge3
python eda.py                              # EDA + figures/eda.png
python models/mean_baseline.py             # one script per model -> results/<model>.json
python models/bias_baseline.py
python models/user_knn.py
python models/item_knn.py
python models/matrix_factorization.py
python summarize.py                        # comparison table -> results/summary.csv
python nested_cv_final.py                  # nested CV for the final choice
python make_predictions.py                 # fits the final model on all training data -> predictions.csv
```
The notebook `challenge3_final_notebook.ipynb` walks through the whole analysis with outputs (`make_notebook.py` rebuilds it). Everything is seeded (`random_state=42`), so results are reproducible.

## Files
`common.py` (data, RMSE, CV) | `recommenders.py` (all models) | `models/` (one script per model + `_template.py`) | `results/` (JSON results, out-of-fold predictions, `final_model.json`) | `figures/` | `TEAM_PLAN.md`

## Team contributions (see the Pull Requests / commit history)
* **Andres:** shared framework and leakage-safe validation, EDA, mean/bias baselines, matrix factorization, nested CV, final model, notebook, README, predictions.
* **Sarah (pending):** assigned user-based KNN run and tuning, extra user-KNN variant, and PR review. Update this entry after her PR is merged.
* **Lucas (pending):** assigned item-based KNN run and tuning, extra ensemble/variant, and PR review. Update this entry after his PR is merged.
