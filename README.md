# Movie Matcher

**Work in progress.**

Movie Matcher links any two films with a chain of five, where each step should
feel like a natural "if you liked that, try this". It takes about 200 well-known
films from Wikidata and reads their plot summaries from Wikipedia. Each plot is
turned into an embedding (BAAI/bge-small-en-v1.5 via fastembed), so films can
be compared on vibe: 0.8 × plot similarity + 0.2 × genre overlap (placeholder
weights, see `src/config.py`). Films link when one is among the other's 10
closest on vibe. Shared directors, writers or stars are a fallback when there
is no vibe link. Each chain is scored on how close its middle films sit to
points 25%, 50% and 75% of the way between the two ends, and the three best
chains share no middle film.

## Setup

Python 3.14.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
```

## Scripts

Run from the project root. The first run fetches film data and plots, and
caches them in `data/raw/` (not tracked). It also downloads the embedding
model. Later runs use the cache.

| Script | What it shows |
|---|---|
| `scripts\try_chain.py "Toy Story" "The Godfather"` | The 3 best chains between two films and what links each step |
| `scripts\check_graph.py` | How many film pairs can be chained, and which films turn up most often |
| `scripts\check_vibe.py` | Plot coverage, similarity spread and nearest neighbours |
| `scripts\check_coverage.py` | How complete the Wikidata film data is |
| `scripts\check_starring.py` | How well Wikipedia "Starring" lists cover the cast order |

For example:

```
.venv\Scripts\python scripts\try_chain.py "Toy Story" "The Godfather"
```

## Tests

```
.venv\Scripts\ruff check .
.venv\Scripts\pytest
```

Tests use fakes and cached fixtures. They make no network calls and download
no models.

## Data credits

- Film data from [Wikidata](https://www.wikidata.org/), CC0.
- Starring lists and plot summaries from [Wikipedia](https://en.wikipedia.org/),
  CC BY-SA 4.0.
