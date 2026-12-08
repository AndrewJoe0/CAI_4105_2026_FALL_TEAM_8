"""EDA for Challenge 3: rating distribution, user/item activity, sparsity. Uses TRAIN data only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, load_train, load_test

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
tr, te = load_train(), load_test()

n_users, n_items = tr.user_id.nunique(), tr.item_id.nunique()
n_ratings = len(tr)
print(f"train ratings: {n_ratings}   users: {n_users}   items: {n_items}")
print(f"sparsity of the TRAIN user-item matrix: {1 - n_ratings / (n_users * n_items):.2%} empty "
      f"(density {n_ratings / (n_users * n_items):.2%})")
print(f"duplicate (user,item) pairs in train: {tr.duplicated(['user_id', 'item_id']).sum()}")
print(f"missing values in train:\n{tr.isna().sum().to_string()}")
print("\nrating distribution:\n", tr.rating.value_counts(normalize=True).sort_index().round(3).to_string())
print(f"mean {tr.rating.mean():.3f}  std {tr.rating.std():.3f}  min {tr.rating.min()}  max {tr.rating.max()}")

per_user, per_item = tr.groupby("user_id").size(), tr.groupby("item_id").size()
print("\nratings per user:\n", per_user.describe().round(2).to_string())
print("\nratings per item:\n", per_item.describe().round(2).to_string())

# cold start check: how many TEST rows involve a user or item that never appears in train?
cold_u = ~te.user_id.isin(tr.user_id); cold_i = ~te.item_id.isin(tr.item_id)
print(f"\ntest rows with an unseen user: {cold_u.sum()}   unseen item: {cold_i.sum()}   either: {(cold_u | cold_i).sum()}")
print(f"test pairs that also appear in train: {te.merge(tr, on=['user_id', 'item_id']).shape[0]}")

fig, ax = plt.subplots(2, 3, figsize=(14, 7))
tr.rating.value_counts().sort_index().plot.bar(ax=ax[0, 0], color="#4C72B0"); ax[0, 0].set_title("Rating distribution")
ax[0, 1].hist(per_user, bins=25, color="#4C72B0"); ax[0, 1].set_title("Ratings per user")
ax[0, 2].hist(per_item, bins=25, color="#4C72B0"); ax[0, 2].set_title("Ratings per item")
ax[1, 0].hist(tr.groupby("user_id").rating.mean(), bins=25, color="#55A868"); ax[1, 0].set_title("Mean rating per user")
ax[1, 1].hist(tr.groupby("item_id").rating.mean(), bins=25, color="#55A868"); ax[1, 1].set_title("Mean rating per item")
M = np.zeros((tr.user_id.max() + 1, tr.item_id.max() + 1)); M[tr.user_id, tr.item_id] = 1
ax[1, 2].imshow(M[1:, 1:], cmap="Greys", aspect="auto", interpolation="nearest"); ax[1, 2].set_title("Observed entries (black) = sparsity")
for a in ax.flat[:5]: a.set_ylabel("count")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=130)
print("saved figures/eda.png")
