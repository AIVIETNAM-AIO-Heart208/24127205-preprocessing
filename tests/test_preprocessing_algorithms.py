"""Regression tests for the preprocessing implementations."""

from collections import Counter
from itertools import combinations

import numpy as np
from matplotlib.figure import Figure

from preprocessing.embedding import fuzzy_graph, umap_2d
from preprocessing.text import Word2VecMean, cbow_windows
from preprocessing.word_layout import draw_word_cloud


def test_umap_fuzzy_union_and_embedding_with_duplicate_rows():
    data = np.array([[0, 0], [0, 0], [1, 0], [0, 1], [1, 1], [2, 1]])
    graph = fuzzy_graph(data, n_neighbors=3).toarray()
    np.testing.assert_allclose(graph, graph.T)
    assert not graph.diagonal().any()
    assert graph[0, 1] == 1
    assert np.isfinite(graph).all() and ((0 <= graph) & (graph <= 1)).all()
    first = umap_2d(data, 3, 0.1, 42, epochs=8)
    second = umap_2d(data, 3, 0.1, 42, epochs=8)
    assert first.shape == (6, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(first, second)


def test_word_cloud_respects_canvas_and_glyph_boundaries():
    ax = Figure().subplots()
    words = Counter({"film": 20, "great": 12, "plot": 6, "story": 3})
    boxes = draw_word_cloud(ax, words, "black", 42)
    assert set(boxes) == set(words)
    for box, patch in zip(boxes.values(), ax.patches):
        left, bottom, right, top = box
        assert 0 <= left < right <= 650 and 0 <= bottom < top <= 265
        glyph = patch.get_path().get_extents()
        assert left <= glyph.xmin < glyph.xmax <= right
        assert bottom <= glyph.ymin < glyph.ymax <= top
    for (left, bottom, right, top), (
        other_l,
        other_b,
        other_r,
        other_t,
    ) in combinations(boxes.values(), 2):
        assert (
            right <= other_l or other_r <= left or top <= other_b or other_t <= bottom
        )


def test_cbow_windows_keep_reviews_separate_and_exclude_empty_contexts():
    windows = cbow_windows([np.array([1, 2]), np.array([3, 0, 4])], window=1)
    np.testing.assert_array_equal(windows, [[0, 1, 2], [1, 2, 0]])


def test_cbow_windows_returns_empty_after_subsampling():
    windows = cbow_windows([np.array([], dtype=np.int32)], window=5)
    assert windows.shape == (0, 11)
    assert windows.dtype == np.int32


def test_cbow_fit_with_empty_epochs_on_cpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Word2VecMean(min_count=1).fit(["a b"])
    assert set(model.vocabulary_) == {"a", "b"}
    assert model.vectors_.shape == (3, model.dimensions)
    assert np.isfinite(model.vectors_).all()
    vectors = model.transform(["a b", "unknown"])
    assert vectors.shape == (2, model.dimensions)
    assert np.isfinite(vectors).all()
    np.testing.assert_array_equal(vectors[1], np.zeros(model.dimensions))


def test_cbow_updates_embeddings_on_cpu(monkeypatch):
    import torch

    from preprocessing.config import RANDOM_STATE

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Word2VecMean(dimensions=8, window=2, min_count=2, epochs=2)
    review = "good acting movie great film story happy ending " * 200
    model.fit([review] * 3 + ["unique"])
    initial = (
        np.random.default_rng(RANDOM_STATE)
        .uniform(-0.5, 0.5, model.vectors_.shape)
        .astype(np.float32)
        / model.dimensions
    )
    assert model.device_ == "cpu"
    assert np.isfinite(model.vectors_).all()
    assert not np.allclose(model.vectors_[1:], initial[1:])
    expected = model.vectors_[
        [model.vocabulary_["good"], model.vocabulary_["great"]]
    ].mean(axis=0)
    result = model.transform(["good great", "unique", ""])
    np.testing.assert_allclose(result[0], expected)
    assert not result[1:].any()
    assert "good" not in dict(model.most_similar("good"))
