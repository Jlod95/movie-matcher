import numpy as np
import pytest

from src import vibe
from src.wikipedia import extract_plot


def film(film_id):
    return {"id": film_id, "wikipedia_url": f"https://en.wikipedia.org/wiki/{film_id}"}


class FakeEmbedder:
    """Tiny deterministic stand-in for the real model: [words, letters 'a', 1]."""

    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        return np.array([[len(t.split()), t.count("a"), 1.0] for t in texts])


@pytest.fixture
def plots(tmp_path, monkeypatch):
    """Fake plots keyed by Wikipedia title; snapshot goes to a temp folder."""
    fake = {"A": "a cat sat " * 20, "B": "dogs bark loudly " * 30, "C": ""}
    monkeypatch.setattr(vibe, "fetch_plot", lambda title: fake[title])
    monkeypatch.setattr(vibe, "SNAPSHOT_PATH", tmp_path / "vibe.npz")
    return fake


def test_600_words_make_3_overlapping_chunks():
    words = [f"w{i}" for i in range(600)]
    chunks = vibe.chunk_words(" ".join(words))

    assert len(chunks) == 3  # words 0-250, 200-450, 400-600
    assert [len(c.split()) for c in chunks] == [250, 250, 200]
    first, second = chunks[0].split(), chunks[1].split()
    assert first[-50:] == second[:50]
    assert chunks[-1].split()[-1] == "w599"


def test_short_and_empty_text():
    assert vibe.chunk_words("just a few words") == ["just a few words"]
    assert vibe.chunk_words("") == []
    assert vibe.chunk_words("   \n ") == []


def test_film_with_empty_plot_is_skipped(plots):
    snapshot = vibe.embed_plots([film("A"), film("B"), film("C")], embed=FakeEmbedder())

    assert snapshot["ids"] == ["A", "B"]
    assert np.allclose(np.linalg.norm(snapshot["vectors"], axis=1), 1.0)


def test_all_plots_empty(plots):
    snapshot = vibe.embed_plots([film("C")], embed=FakeEmbedder())
    assert snapshot["ids"] == []


def test_snapshot_reused_until_hash_changes(plots):
    films = [film("A"), film("B")]
    embedder = FakeEmbedder()

    first = vibe.embed_plots(films, embed=embedder)
    second = vibe.embed_plots(films, embed=embedder)
    assert embedder.calls == 1  # second call loaded the snapshot
    assert second["hash"] == first["hash"]

    plots["B"] = "an entirely different plot " * 10
    third = vibe.embed_plots(films, embed=embedder)
    assert embedder.calls == 2
    assert third["hash"] != first["hash"]


def test_nearest_excludes_itself_and_ranks_by_cosine(plots):
    plots["D"] = "a cat sat " * 21  # nearly the same as A
    vibe.embed_plots([film("A"), film("B"), film("D")], embed=FakeEmbedder())

    result = vibe.nearest("A", k=2)
    assert [film_id for film_id, _ in result] == ["D", "B"]
    assert result[0][1] > result[1][1]


def test_extract_plot_prefers_plot_then_synopsis_then_lead():
    article = (
        "Lead text.\n\n== Synopsis ==\nShort synopsis.\n\n"
        "== Plot ==\nPart one.\n=== Act two ===\nPart two.\n\n== Cast ==\nNames."
    )
    assert extract_plot(article) == "Part one.\nPart two."
    assert extract_plot("Lead.\n== Synopsis ==\nSyn.\n== Cast ==\nX") == "Syn."
    assert extract_plot("Only a lead.\n== Cast ==\nX") == "Only a lead."
    assert extract_plot("") == ""


def test_centring_makes_the_average_vector_zero():
    rng = np.random.default_rng(0)
    vectors = rng.normal(loc=2.0, size=(20, 8))  # all share a big common direction

    centred, mean = vibe.mean_centre(vectors)

    assert np.allclose(mean, vectors.mean(axis=0))
    assert np.allclose((vectors - mean).mean(axis=0), 0)  # zero before re-normalising
    assert np.allclose(np.linalg.norm(centred, axis=1), 1.0)
    # The shared direction is gone, so the centred vectors no longer all agree.
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    assert (centred @ centred.T).mean() < (unit @ unit.T).mean()


def test_snapshot_stores_the_mean(plots):
    plots["D"] = "an owl at night " * 15
    snapshot = vibe.embed_plots([film("A"), film("B"), film("D")], embed=FakeEmbedder())

    assert np.allclose(snapshot["mean"], snapshot["raw_vectors"].mean(axis=0))
    expected, _ = vibe.mean_centre(snapshot["raw_vectors"])
    assert np.allclose(snapshot["vectors"], expected)
