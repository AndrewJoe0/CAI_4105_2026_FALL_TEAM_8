# Challenge 3 - Team plan (recommender system, metric = RMSE)

## How the code works (read this first, 2 minutes)
* `common.py` - loads data, defines RMSE, and the **5-fold cross-validation over ratings** (same folds for every model).
  A model is always fitted on the training folds only, so validation ratings never touch the user-item matrix (rubric item).
* `recommenders.py` - the models (MeanBaseline, BiasBaseline, KNNCollaborativeFilter, MatrixFactorization).
* `models/<name>.py` - one small script per model. Run it with `python models/user_knn.py`; it prints the default result,
  tries the settings grid, and saves `results/<name>.json`.
* `summarize.py` - builds the one comparison table from all `results/*.json`.

## Who does what (3 people)
| Person | Task | Files |
|---|---|---|
| **Andres** | EDA, Mean baseline, Bias baseline, **Matrix Factorization**, final model choice, final notebook, README, `predictions.csv` | `eda.py`, `models/mean_baseline.py`, `models/bias_baseline.py`, `models/matrix_factorization.py`, notebook, README |
| **Sarah** | **User-based KNN**: run + tune (neighbours, similarity, shrinkage); write 1 short paragraph on what the best settings mean; **extra model**: user-based KNN with a different idea (e.g. different `min_similarity`, or Pearson vs cosine analysis) saved as its own `models/` script | `models/user_knn.py` (+ one extra script) |
| **Lucas** | **Item-based KNN**: same as A for items; **extra model**: e.g. an average of Item KNN + MF predictions (an ensemble) using the saved out-of-fold files in `results/oof/` | `models/item_knn.py` (+ one extra script) |

Everyone: work on **your own branch**, open a **pull request**, and have one other person leave a real review comment.
(GitHub activity is how the instructor checks that everyone contributed.)

## Steps for Sarah and Lucas
1. `git pull` and create a branch: `git checkout -b challenge3-<yourname>`
2. Put the two CSVs in `challenge3/data/`.
3. Run your script(s): `cd challenge3 && python models/user_knn.py`
4. **Check the best settings against the edges of the grid** (e.g. best k is the largest k in the list?). If yes, add bigger/smaller values and re-run.
5. Commit your script + `results/<name>.json`, push, open a PR into `main`.
6. Write 3-4 sentences in the PR: best settings, validation RMSE, train RMSE (the gap = overfitting), how long it took.

## Rules to remember
Use only the training data to develop/tune. The test file is only used by `make_predictions.py`. No external data.
Predictions are decimals between 1 and 5, never rounded. Each person submits their own Peer-review form.
