"""Training data: the XKCD color survey (2010).

People were shown random RGB colors and typed a name for each, 3.4 million
answers from 150 thousand people. The survey is published as a SQLite dump.
"""

import sqlite3
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://xkcd.com/color/colorsurvey.tar.gz"
CACHE = Path(__file__).parent.parent / "data" / "survey.npz"

# The basic color terms plus the most common specific names.
NAMES = (
    "black", "white", "gray", "red", "maroon", "orange", "salmon", "brown", "tan",
    "yellow", "olive", "lime green", "green", "teal", "cyan", "sky blue", "blue",
    "navy", "purple", "lavender", "magenta", "pink",
)
# Names people use for the same colors: a model trained with them apart called
# 39% of the beige answers tan and 38% of the gold ones yellow. Merging them is
# worth almost 6 points of accuracy (python -m matiz.experiments).
SAME_COLOR = {"beige": "tan", "gold": "yellow", "turquoise": "teal", "peach": "salmon"}
SPELLING = {"grey": "gray", "navy blue": "navy"}
VOCAB = NAMES + tuple(SAME_COLOR)  # every name kept from the survey
# Green alone has 300k answers and white only 2.4k. Without a cap, k-NN votes
# would lean toward the names people typed most.
PER_NAME = 20_000


def load():
    """Every answer that uses a name in VOCAB, as arrays of the same length.

    rgb, name (index into VOCAB), user, spam (the survey's own estimate that
    the user was a spammer) and colorblind. The first call downloads the
    survey (about 90 MB).
    """
    if CACHE.exists():
        data = dict(np.load(CACHE))
        if tuple(data.pop("vocab")) == VOCAB:  # otherwise the names changed since it was saved
            return data
    data = _download()
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, vocab=VOCAB, **data)
    return data


def held_out_users(data, share=0.2, seed=0):
    """Mark a random share of the people. Their answers are held out together,
    so a model is scored on how strangers name colors, not on habits it saw."""
    users = np.unique(data["user"])
    chosen = np.random.default_rng(seed).choice(users, int(len(users) * share), replace=False)
    return np.isin(data["user"], chosen)


def sample(data, rows, merge=True, per_name=PER_NAME, seed=0):
    """rgb and names of the rows (a boolean mask), at most per_name per name."""
    vocab = np.array([SAME_COLOR.get(name, name) for name in VOCAB] if merge else VOCAB)
    names = vocab[data["name"][rows]]
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(names == name))[:per_name] for name in np.unique(names)])
    return data["rgb"][rows][keep], names[keep]


def _download():
    with urlopen(URL) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
        member = next(m for m in tar if m.name == "mainsurvey_sqldump.txt")
        dump = tar.extractfile(member).read().decode(errors="replace")
    db = sqlite3.connect(":memory:")
    db.executescript(dump)  # about 25 s
    rows = db.execute("""
        SELECT a.r, a.g, a.b, coalesce(a.colorname, ''), a.user_id, coalesce(u.spamprob, 1), u.colorblind = 1
        FROM answers a JOIN users u ON u.id = a.user_id
    """)
    index = {name: i for i, name in enumerate(VOCAB)}
    kept = []
    for r, g, b, name, user, spam, colorblind in rows:
        name = " ".join(name.lower().split())
        if (i := index.get(SPELLING.get(name, name))) is not None:
            kept.append((r, g, b, i, user, spam, colorblind))
    r, g, b, name, user, spam, colorblind = zip(*kept)
    return {
        "rgb": np.array([r, g, b], dtype=np.uint8).T,
        "name": np.array(name, dtype=np.uint8),
        "user": np.array(user, dtype=np.int32),
        "spam": np.array(spam, dtype=np.float32),
        "colorblind": np.array(colorblind, dtype=bool),
    }
