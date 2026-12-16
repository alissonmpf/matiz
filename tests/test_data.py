import numpy as np

from matiz.data import VOCAB, held_out_users, sample


def survey(names, users):
    """Answers in the shape load() returns, one per name index and user."""
    return {
        "rgb": np.arange(len(names) * 3, dtype=np.uint8).reshape(-1, 3),
        "name": np.array([VOCAB.index(name) for name in names], dtype=np.uint8),
        "user": np.array(users),
    }


def test_each_user_lands_on_one_side_only():
    data = survey(["red"] * 1000, np.arange(1000) % 100)
    test = held_out_users(data)
    assert set(data["user"][test]).isdisjoint(data["user"][~test])
    assert len(set(data["user"][test])) == 20


def test_sample_caps_each_name_and_merges_same_colors():
    data = survey(["tan"] * 5 + ["beige"] * 5 + ["red"] * 2, range(12))
    everything = np.ones(12, dtype=bool)

    _, names = sample(data, everything, per_name=6)
    assert sorted(names.tolist()) == ["red"] * 2 + ["tan"] * 6

    _, names = sample(data, everything, merge=False, per_name=6)
    assert sorted(names.tolist()) == ["beige"] * 5 + ["red"] * 2 + ["tan"] * 5


def test_sample_keeps_colors_with_their_names():
    data = survey(["red", "blue", "red"], range(3))
    rgb, names = sample(data, np.array([True, True, False]))
    assert {name: color.tolist() for name, color in zip(names, rgb)} == {"red": [0, 1, 2], "blue": [3, 4, 5]}
