"""Find the dominant colors of an image and name them."""

import numpy as np
from sklearn.cluster import KMeans

# sRGB to CIE XYZ, and the D65 white point.
_RGB_TO_XYZ = np.array([
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def linear_rgb(rgb):
    """Undo the sRGB gamma curve: rows of 0-255 to linear light, 0-1."""
    c = np.asarray(rgb, dtype=float) / 255
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def rgb_to_lab(rgb):
    """Convert rows of sRGB (0-255) to CIELAB.

    In Lab, Euclidean distance roughly follows how different two colors look,
    which is what both k-means and k-NN measure.
    """
    t = linear_rgb(rgb) @ _RGB_TO_XYZ.T / _WHITE
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def dominant_colors(image, k=10):
    """Group the pixels of a PIL image into k colors: [(rgb, share)], largest first."""
    image = image.convert("RGBA")
    image.thumbnail((200, 200))  # more pixels make k-means slower, not more accurate
    rgba = np.asarray(image).reshape(-1, 4)
    pixels = rgba[rgba[:, 3] > 0, :3]  # transparent pixels are background
    k = min(k, len(np.unique(pixels, axis=0)))
    labels = KMeans(k, n_init="auto", random_state=0).fit_predict(rgb_to_lab(pixels))
    # The mean RGB of each cluster, so the Lab centers never need converting back.
    colors = [(pixels[labels == i].mean(axis=0).round().astype(int), np.mean(labels == i)) for i in range(k)]
    return sorted(colors, key=lambda c: -c[1])


def describe(image, model, k=10):
    """Name the dominant colors: [(name, runner_up, rgb, share)], largest first.

    runner_up is the second most voted name when no name got half the votes,
    else None. Clusters with the same name are merged and keep the runner-up
    and swatch of the larger one.
    """
    colors = dominant_colors(image, k)
    votes = model.predict_proba(np.array([rgb for rgb, _ in colors]))
    found = {}
    for (rgb, share), vote in zip(colors, votes):
        first, second = np.argsort(-vote)[:2]
        name = model.classes_[first]
        if name in found:
            found[name][2] += share
        else:
            found[name] = [model.classes_[second] if vote[first] < 0.5 else None, rgb, share]
    return sorted(((name, *rest) for name, rest in found.items()), key=lambda c: -c[3])
