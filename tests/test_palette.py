import numpy as np
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier

from matiz.palette import describe, dominant_colors, rgb_to_lab


def stripes(*colors):
    """An image with one vertical stripe of each color, all the same width."""
    return Image.fromarray(np.repeat(np.array(colors, dtype=np.uint8), 10, axis=0)[None].repeat(10, axis=0))


def test_rgb_to_lab_matches_reference_values():
    lab = rgb_to_lab([[255, 255, 255], [0, 0, 0], [255, 0, 0]])
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=0.05)


def test_dominant_colors_finds_each_stripe():
    colors = dominant_colors(stripes((255, 0, 0), (255, 0, 0), (0, 0, 255)))
    assert len(colors) == 2  # k shrinks to the number of distinct colors
    (first, first_share), (second, second_share) = colors
    assert first.tolist() == [255, 0, 0] and np.isclose(first_share, 2 / 3)
    assert second.tolist() == [0, 0, 255] and np.isclose(second_share, 1 / 3)


def test_transparent_pixels_are_ignored():
    image = stripes((0, 0, 0), (0, 200, 0)).convert("RGBA")
    pixels = np.asarray(image).copy()
    pixels[:, :10, 3] = 0
    [(rgb, share)] = dominant_colors(Image.fromarray(pixels))
    assert rgb.tolist() == [0, 200, 0] and share == 1


def test_describe_merges_clusters_with_the_same_name():
    model = KNeighborsClassifier(n_neighbors=1).fit([[255, 0, 0], [0, 0, 255]], ["red", "blue"])
    found = describe(stripes((0, 0, 255), (20, 20, 200), (255, 0, 0)), model)
    assert [(name, runner_up, round(share, 3)) for name, runner_up, _, share in found] == [
        ("blue", None, 0.667),
        ("red", None, 0.333),
    ]


def test_describe_gives_a_runner_up_when_the_vote_is_split():
    # k = 7 over 7 answers: every color gets 3 votes for blue, 2 for teal, 1 each for the rest.
    names = ["blue", "blue", "blue", "teal", "teal", "navy", "cyan"]
    model = KNeighborsClassifier(n_neighbors=7).fit([[0, 0, 255]] * 7, names)
    [(name, runner_up, _, _)] = describe(stripes((0, 0, 255)), model)
    assert (name, runner_up) == ("blue", "teal")
