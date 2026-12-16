"""Train the color namer and score it on people it has not seen.

    uv run python -m matiz.train
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import top_k_accuracy_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from matiz.data import PER_NAME, held_out_users, load, sample
from matiz.palette import rgb_to_lab

MODEL = Path(__file__).parent.parent / "models" / "namer.pkl"


def split(data, merge=True, rows=None):
    """(x_train, y_train, x_test, y_test). rows, a boolean mask, limits the training side."""
    test = held_out_users(data)
    train = ~test if rows is None else ~test & rows
    # The test side keeps the training side's balance between names.
    return (*sample(data, train, merge), *sample(data, test, merge, per_name=PER_NAME // 4))


def scores(model, x, y):
    """Accuracy, and how often the right name is among the 2 and the 3 most voted."""
    votes = model.predict_proba(x)
    return [top_k_accuracy_score(y, votes, k=k, labels=model.classes_) for k in (1, 2, 3)]


def namer(space=rgb_to_lab, k=50, **knn):
    # People disagree on the same color, so a vote of many neighbors works
    # better than the single closest answer.
    return make_pipeline(FunctionTransformer(space), KNeighborsClassifier(n_neighbors=k, **knn))


def main():
    x_train, y_train, x_test, y_test = split(load())
    print(f"{len(x_train):,} answers to train on, {len(x_test):,} to test, {len(set(y_train))} names")

    # Baseline: the name whose average color is closest.
    baseline = make_pipeline(FunctionTransformer(rgb_to_lab), NearestCentroid()).fit(x_train, y_train)
    print(f"nearest centroid  accuracy {baseline.score(x_test, y_test):.1%}")

    model = namer().fit(x_train, y_train)
    accuracy, top2, top3 = scores(model, x_test, y_test)
    print(f"k-NN (k=50)       accuracy {accuracy:.1%}, top-2 {top2:.1%}, top-3 {top3:.1%}")
    split_vote = np.mean(model.predict_proba(x_test).max(axis=1) < 0.5)
    print(f"no name gets half the votes for {split_vote:.0%} of the test colors")

    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_bytes(pickle.dumps(model))
    print(f"saved {MODEL}")


if __name__ == "__main__":
    main()
