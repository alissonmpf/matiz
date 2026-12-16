# Matiz

[![tests](https://github.com/alissonmpf/matiz/actions/workflows/tests.yml/badge.svg)](https://github.com/alissonmpf/matiz/actions/workflows/tests.yml)

Open an image and see which colors it has: a name, a share and a hex code for each.

![Matiz showing The Starry Night: gray or navy 46%, navy 34%, black 17%, tan 3%](docs/starry-night.png)

## How it works

1. **k-means finds the main colors.** The image is scaled down to 200 px and its pixels are grouped
   into 10 clusters in CIELAB, where the distance between two colors follows how different they
   look. Each cluster gives a color and the share of the image it covers. Transparent pixels are
   left out.
2. **k-NN names each color.** The classifier was trained on the
   [XKCD color survey](https://blog.xkcd.com/2010/05/03/color-survey-results/), where 150 thousand
   people were shown random colors and typed a name for each. Answers that use one of 22 common
   names are kept, with at most 20,000 per name so that frequent names like green don't outvote rare
   ones like white. Names people use for the same colors count as one: beige as tan, gold as
   yellow, turquoise as teal, peach as salmon.
3. **When the vote is split, the runner-up is shown too.** The 50 neighbors vote; if no name gets
   half the votes, the window shows both, as in "gray / navy". That happens for 19% of colors.
4. **Clusters with the same name are merged**, so two shades of blue show up as one "blue".

## Results

A fifth of the people who answered are held out, with all their answers, so the model is scored on
how strangers name colors. It trains on 397,409 answers and is tested on 98,783.

| Model | Accuracy | Top-2 | Top-3 |
|---|---|---|---|
| Nearest centroid (baseline) | 56.8% | | |
| k-NN, k = 50 | 65.6% | 86.3% | 93.3% |

People often disagree on a name: one says teal and the next says cyan for the same color. That caps
how high plain accuracy can go, which is why the runner-up is worth showing.

### What did and didn't help

`uv run python -m matiz.experiments` prints this table and draws the confusion matrix below. Every
row but the last keeps the original 26 names.

| Change | Accuracy | Top-2 | Top-3 |
|---|---|---|---|
| k-NN, k = 50, CIELAB, 26 names (starting point) | 59.9% | 81.4% | 90.3% |
| One neighbor (k = 1) | 48.4% | 49.9% | 50.1% |
| 150 neighbors | 60.2% | 81.9% | 90.9% |
| OKLab instead of CIELAB | 60.0% | 81.4% | 90.3% |
| Votes weighted by distance | 59.4% | 80.3% | 88.9% |
| Gradient boosting instead of k-NN | 59.8% | 81.4% | 90.5% |
| Training without likely spammers and colorblind people | 59.9% | 81.4% | 90.2% |
| Merging names used for the same colors (the model in use) | 65.6% | 86.3% | 93.3% |

With one neighbor there is no real second guess, so its top-2 and top-3 barely move. Going from 50
to 150 neighbors adds 0.3 points and makes every prediction almost three times slower, so 50 stays. The
color space, the model and the data cleaning all land within half a point of each other; only the
names moved the score. The confusion matrix shows why: 39% of the beige answers were predicted as
tan, 38% of the gold ones as yellow and 32% of the turquoise ones as teal.

![Confusion matrix of the 26-name model](docs/confusion.png)

## Run it

Requires Python 3.15 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python -m matiz.train                          # downloads the survey (about 90 MB) once, then trains
uv run python -m matiz samples/starry-night.jpg       # or run it without a path and pick an image
uv run python -m matiz.experiments                    # the table and the confusion matrix above
uv run pytest
```

## Layout

```
matiz/
  data.py          downloads the survey, splits people into train and test, caps each name
  train.py         trains the namer, prints its scores, saves models/namer.pkl
  experiments.py   scores the alternatives in the table above
  palette.py       sRGB to CIELAB, k-means, naming
  __main__.py      the Tk window
tests/             checks on small generated images and survey rows, run on every push
samples/           two public domain paintings to try
```

## Credits

- Color names: the XKCD color survey by Randall Munroe (2010). It is downloaded when you train, not
  stored in this repository.
- Sample images, from Wikimedia Commons, public domain: *The Starry Night* by Vincent van Gogh
  (1889) and *The Great Wave off Kanagawa* by Katsushika Hokusai (about 1831).

## License

MIT, see [LICENSE](LICENSE).
