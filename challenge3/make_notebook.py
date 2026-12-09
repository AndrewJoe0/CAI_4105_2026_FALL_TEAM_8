"""Builds challenge3_final_notebook.ipynb (then execute it with:  jupyter nbconvert --to notebook --execute --inplace challenge3_final_notebook.ipynb)"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t)); code = lambda t: C.append(nbf.v4.new_code_cell(t))

md("""# Challenge 3 - Recommender system (predict the rating a user gives an item)
**Metric:** RMSE (lower is better). **Data:** `challenge3_train.csv` (7,500 ratings, has `rating`) and `challenge3_test.csv` (2,500 pairs, no rating).
This notebook only uses the training file for development and tuning. The test file is used once, at the end, to write `predictions.csv`.

**Plan:** 1) explore the data, 2) set up a leakage-safe validation, 3) the four required models + a stronger baseline, 4) tuning, 5) choose the final model, 6) predictions.""")
code("""import json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import load_train, load_test, rmse, get_cv, cv_evaluate
from recommenders import MeanBaseline, BiasBaseline, KNNCollaborativeFilter, MatrixFactorization, AverageEnsemble
warnings.filterwarnings("ignore")
train, test = load_train(), load_test()
print(train.shape, test.shape); train.head()""")
md("## 1. Exploratory data analysis (training data only)")
code("""n_users, n_items, n = train.user_id.nunique(), train.item_id.nunique(), len(train)
print(f"{n} ratings, {n_users} users, {n_items} items")
print(f"sparsity of the user-item matrix: {1 - n/(n_users*n_items):.2%} of the cells are empty (density {n/(n_users*n_items):.2%})")
print("missing values:", int(train.isna().sum().sum()), "| duplicate (user,item) pairs:", int(train.duplicated(['user_id','item_id']).sum()))
print(train.rating.value_counts(normalize=True).sort_index().round(3).to_string())
print("mean rating:", round(train.rating.mean(), 3))
per_user, per_item = train.groupby('user_id').size(), train.groupby('item_id').size()
print("ratings per user:", per_user.describe()[['min','25%','50%','75%','max']].to_dict())
print("ratings per item:", per_item.describe()[['min','25%','50%','75%','max']].to_dict())
print("test rows with an unseen user or item (cold start):", int((~test.user_id.isin(train.user_id) | ~test.item_id.isin(train.item_id)).sum()))""")
code("""fig, ax = plt.subplots(2, 3, figsize=(14, 7))
train.rating.value_counts().sort_index().plot.bar(ax=ax[0,0], color="#4C72B0"); ax[0,0].set_title("Rating distribution")
ax[0,1].hist(per_user, bins=25, color="#4C72B0"); ax[0,1].set_title("Ratings per user")
ax[0,2].hist(per_item, bins=25, color="#4C72B0"); ax[0,2].set_title("Ratings per item")
ax[1,0].hist(train.groupby('user_id').rating.mean(), bins=25, color="#55A868"); ax[1,0].set_title("Mean rating per user")
ax[1,1].hist(train.groupby('item_id').rating.mean(), bins=25, color="#55A868"); ax[1,1].set_title("Mean rating per item")
M = np.zeros((train.user_id.max()+1, train.item_id.max()+1)); M[train.user_id, train.item_id] = 1
ax[1,2].imshow(M[1:,1:], cmap="Greys", aspect="auto", interpolation="nearest"); ax[1,2].set_title("Observed cells (black) = sparsity")
plt.tight_layout(); plt.show()""")
md("""**What the EDA tells us**
* The matrix is about **81% empty**: every user rated only ~37 of 200 items on average, so most user-item pairs are *unknown*, not zero. All models below use **only the observed ratings** (a mask marks what is observed); a missing rating is never treated as 0.
* Ratings are **skewed high** (about 71% are 4 or 5, mean 3.92), so the average rating alone is already a decent guess and users/items differ a lot in how generous or popular they are. This is why *user and item bias* terms matter.
* User activity varies a lot (13 to 80 ratings); item activity is more even (23 to 67). Every test user and item also appears in training, so there is **no cold start problem** here (the models still fall back to the baseline if an id is unseen).""")
md("""## 2. Validation strategy (no leakage)
We use **5-fold cross-validation over the rating rows** (same folds, `random_state=42`, for *every* model). For each fold the model is fitted **only on the training part**: the user-item matrix, the similarities, the means and the latent factors are all built inside `fit(train_fold)`. The validation ratings are only used to compute RMSE. Predictions are clipped to [1, 5] and never rounded.
The same strategy is used for comparing, tuning and selecting models. Because the final choice is made on the same folds as the tuning, we also run a **nested cross-validation** (section 5) for an honest estimate.""")
md("## 3. Models (default settings first)")
code("""cv = get_cv()
defaults = {
    "Mean baseline (global mean)": MeanBaseline("global"),
    "Bias baseline (mean + user + item bias)": BiasBaseline(),
    "User-based KNN": KNNCollaborativeFilter(mode="user"),
    "Item-based KNN": KNNCollaborativeFilter(mode="item"),
    "Matrix factorization": MatrixFactorization(),
}
rows = []
for name, m in defaults.items():
    r, _ = cv_evaluate(m, train, cv)
    rows.append({"model": name, "validation RMSE": r["val_rmse_mean"], "std over folds": r["val_rmse_std"], "train RMSE": r["train_rmse_mean"]})
pd.DataFrame(rows).round(4)""")
md("""* **Mean baseline**: every prediction = overall mean.
* **User-based KNN**: predict from the *k most similar users* who rated the item.
* **Item-based KNN**: predict from the *k most similar items* the user rated.
* **Matrix factorization**: learn a few hidden "taste" factors per user and item (alternating least squares on the observed ratings only).
KNN and MF predict a *deviation* from a bias baseline (global mean + user bias + item bias); with no usable neighbour they fall back to it.""")
md("## 4. Tuning (number of neighbors, similarity measure, number of latent factors)")
code("""summary = pd.read_csv("results/summary.csv")
summary[["model","default_val_rmse","tuned_val_rmse","val_std","train_rmse","gap","settings_tried","best_params"]].round(4)""")
code("""for f, title in [("user_knn","User KNN"), ("item_knn","Item KNN"), ("matrix_factorization","Matrix Factorization")]:
    r = json.load(open(f"results/{f}.json"))
    print(f"\\n{title}: best {r['best_params']}  validation RMSE {r['tuned']['val_rmse_mean']:.4f}  ({r['n_settings']} settings tried)")
    print(pd.DataFrame([{**x['params'], 'val_rmse': round(x['val_rmse_mean'],4), 'train_rmse': round(x['train_rmse_mean'],4)} for x in r['grid_top10'][:5]]).to_string(index=False))""")
md("""**Tuning notes**
* We checked the best settings against the **edges of each grid** and widened the grids where needed (for example more latent factors and larger k). Beyond about 80 factors matrix factorization is flat (80, 120 and 200 factors all give about 0.893), so the optimum is not an artefact of the grid.
* **Overfitting:** with weak regularization MF reaches a train RMSE of about 0.50 but a validation RMSE of about 0.95 (a big gap = overfitting). Stronger regularization (reg = 0.2) closes much of the gap and gives the best validation RMSE. The KNN models and the bias baseline have small train/validation gaps (little overfitting) but also little gain.
* For KNN, the **raw cosine** similarity was best in this data, and similarity shrinkage mattered little.""")
code("""# similarity measure comparison for the neighbourhood models (same folds, k=50, shrinkage=25)
sim = []
for mode in ["user", "item"]:
    for s in ["cosine", "pearson", "raw_cosine"]:
        r, _ = cv_evaluate(KNNCollaborativeFilter(mode=mode, k=50, similarity=s, shrinkage=25), train, cv)
        sim.append({"mode": mode, "similarity": s, "validation RMSE": round(r["val_rmse_mean"], 4)})
pd.DataFrame(sim).pivot(index="similarity", columns="mode", values="validation RMSE")""")
md("""## 5. Model improvement and selection
The tuned models all land within about 0.004 RMSE of each other, much less than the fold-to-fold noise (about 0.02). The data is mostly *user bias + item bias + noise*, so personalised models add only a small gain. We tried the **average of matrix factorization and item KNN** (the two most different models) and compared everything with a **nested cross-validation** (outer split uses a different seed than the tuning folds; settings are chosen only on the inner folds).""")
code("""nested = json.load(open("results/final_model_nested_cv.json"))
pd.DataFrame({n: {"RMSE mean": round(v["mean"],4), "std": round(v["std"],4), "folds better than bias baseline": f"{v['folds_better_than_bias']}/5"} for n, v in nested.items() if isinstance(v, dict) and "mean" in v}).T""")
code("""final_spec = json.load(open("results/final_model.json")); print(json.dumps(final_spec, indent=1))
final = AverageEnsemble(models=[MatrixFactorization(n_factors=80, reg=0.2, n_iter=10),
                                KNNCollaborativeFilter(mode="item", k=50, similarity="raw_cosine", shrinkage=25)])
res, oof = cv_evaluate(final, train, cv)
print(f"FINAL MODEL 5-fold CV: validation RMSE {res['val_rmse_mean']:.4f} +/- {res['val_rmse_std']:.4f}   (train RMSE {res['train_rmse_mean']:.4f})")
bias_res, _ = cv_evaluate(BiasBaseline(reg_user=5, reg_item=5), train, cv)
print(f"bias baseline for comparison: {bias_res['val_rmse_mean']:.4f}   global mean: {cv_evaluate(MeanBaseline('global'), train, cv)[0]['val_rmse_mean']:.4f}")""")
code("""plt.figure(figsize=(5,4)); plt.scatter(train.rating + np.random.default_rng(0).normal(0, .08, len(train)), oof, s=4, alpha=.3)
plt.plot([1,5],[1,5],"r--"); plt.xlabel("true rating (jittered)"); plt.ylabel("out-of-fold prediction"); plt.title("Final model: out-of-fold predictions"); plt.show()""")
md("""**Final model: average of Matrix Factorization (80 factors, reg 0.2) and Item-based KNN (raw cosine, k = 50, shrinkage 25).**
* **Performance:** best in nested CV (about 0.895 vs 0.897 for the bias baseline) and 4 of 5 outer folds better than the bias baseline; 5-fold CV RMSE about 0.891.
* **Over/underfitting:** MF alone has a larger train/validation gap, but averaging it with the smoother KNN model and strong regularization keeps validation error stable. The gain over the bias baseline is small, so the honest takeaway is that this data has little signal beyond user and item biases; the final model is at least as good as the baseline in every comparison and never much worse.
* **Complexity / compute:** fitting takes a few seconds on a laptop (200 x 200 matrix), so it is cheap. It is more complex than the bias baseline; KNN is easy to explain (similar items), MF is harder to interpret (latent factors).
* **Handling unobserved ratings:** both members use only observed ratings through a mask; missing cells are never treated as zeros.""")
md("## 6. Final predictions (model trained on the complete training data)")
code("""final_full = AverageEnsemble(models=[MatrixFactorization(n_factors=80, reg=0.2, n_iter=10),
                                     KNNCollaborativeFilter(mode="item", k=50, similarity="raw_cosine", shrinkage=25)]).fit(train)
pred = pd.DataFrame({"ID": test["ID"], "rating": final_full.predict(test)})
assert len(pred) == 2500 and pred.ID.is_unique and pred.rating.between(1, 5).all() and pred.rating.notna().all()
saved = pd.read_csv("predictions.csv")
print("matches predictions.csv:", np.allclose(saved.rating, pred.rating), "| ID order identical to test file:", saved.ID.equals(test.ID))
print(pred.rating.describe().round(3).to_dict()); pred.head()""")
nb["cells"] = C
nbf.write(nb, "challenge3_final_notebook.ipynb")
