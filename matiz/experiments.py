"""Try other choices for the namer and print how each one scores.

    uv run python -m matiz.experiments

Every row is scored on the same held-out people. The first rows keep the
merged names apart, as the project started; the confusion matrix of that
model is saved to docs/confusion.png and shows which names overlap.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from matiz.data import VOCAB, load
from matiz.palette import linear_rgb, rgb_to_lab
from matiz.train import namer, scores, split

CONFUSION = Path(__file__).parent.parent / "docs" / "confusion.png"

# Linear sRGB to LMS, and cube-rooted LMS to OKLab (Björn Ottosson, 2020).
_RGB_TO_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_LMS_TO_OKLAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])


def rgb_to_oklab(rgb):
    return np.cbrt(linear_rgb(rgb) @ _RGB_TO_LMS.T) @ _LMS_TO_OKLAB.T


def main():
    data = load()
    kept_apart = split(data, merge=False)
    clean = (data["spam"] < 0.15) & ~data["colorblind"]
    runs = [
        (f"k-NN, k = 50, CIELAB, {len(VOCAB)} names (starting point)", namer(), kept_apart),
        ("One neighbor (k = 1)", namer(k=1), kept_apart),
        ("150 neighbors", namer(k=150), kept_apart),
        ("OKLab instead of CIELAB", namer(rgb_to_oklab), kept_apart),
        ("Votes weighted by distance", namer(weights="distance"), kept_apart),
        ("Gradient boosting instead of k-NN",
         make_pipeline(FunctionTransformer(rgb_to_lab), HistGradientBoostingClassifier(random_state=0)), kept_apart),
        ("Training without likely spammers and colorblind people", namer(), split(data, merge=False, rows=clean)),
        ("Merging names used for the same colors (the model in use)", namer(), split(data)),
    ]
    print("| Change | Accuracy | Top-2 | Top-3 |\n|---|---|---|---|")
    for label, model, (x_train, y_train, x_test, y_test) in runs:
        model.fit(x_train, y_train)
        print(f"| {label} | " + " | ".join(f"{s:.1%}" for s in scores(model, x_test, y_test)) + " |", flush=True)

    x_train, y_train, x_test, y_test = kept_apart
    first = runs[0][1]
    _, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, first.predict(x_test), labels=first.classes_, normalize="true", values_format=".0%",
        cmap="Blues", colorbar=False, ax=ax, text_kw={"fontsize": 6},
    )
    ax.set(title="Where the answers for each name end up (rows add up to 100%)",
           xlabel="Predicted", ylabel="Answered")
    ax.tick_params(axis="x", labelrotation=90)
    plt.tight_layout()
    plt.savefig(CONFUSION, dpi=110)
    print(f"saved {CONFUSION}")


if __name__ == "__main__":
    main()
