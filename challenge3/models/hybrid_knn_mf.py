import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import run_experiment, Recommender
from recommenders import KNNCollaborativeFilter, MatrixFactorization


class HybridKNNMF(Recommender):
    def __init__(self, weight=0.5, n_factors=10, reg=0.1, n_iter=10):
        self.weight = weight
        self.n_factors = n_factors
        self.reg = reg
        self.n_iter = n_iter

    def fit(self, ratings):
        self.knn_ = KNNCollaborativeFilter(
            mode="item",
            k=50,
            similarity="raw_cosine",
            shrinkage=25
        ).fit(ratings)

        self.mf_ = MatrixFactorization(
            n_factors=self.n_factors,
            reg=self.reg,
            n_iter=self.n_iter
        ).fit(ratings)

        return self

    def predict(self, pairs):
        knn_pred = self.knn_.predict(pairs)
        mf_pred = self.mf_.predict(pairs)

        return self.weight * knn_pred + (1 - self.weight) * mf_pred


if __name__ == "__main__":
    run_experiment(
        "Hybrid Item KNN MF",
        HybridKNNMF(),
        {
            "weight": [0.25, 0.4, 0.5, 0.6, 0.75],
            "n_factors": [10, 20],
            "reg": [0.1, 0.3, 0.5]
        },
        note="Weighted ensemble of tuned Item KNN and Matrix Factorization."
    )
