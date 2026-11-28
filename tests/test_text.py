"""Regression tests for IMDb preprocessing."""

import numpy as np
import pandas as pd
import pytest

from preprocessing.text import (
    binary_mi,
    clean,
    collisions,
    imdb_folds,
    lexical_pipeline,
    lexical_tokens,
    normalized_key,
    stop_filter,
    token_statistics,
    vectorizer,
)


def test_escaped_html_and_whitespace():
    assert (
        clean(" Movie &lt;br /&gt; \n was great &amp; funny! ")
        == "Movie was great & funny!"
    )
    assert clean(" \t <br> \r\n") == ""


def test_aggressive_preserves_rating_hashtag_and_punctuation():
    assert (
        clean("@sam #Brilliant <br> https://example.com! 10/10 2020", "aggressive")
        == "brilliant ! 10/10 num"
    )


@pytest.mark.parametrize("strategy", ["minimal", "expand", "aggressive"])
def test_decimal_ratings_stay_single_tokens(strategy):
    review = clean("8.5/10! 7/10 and 3.25 stars.", strategy)
    assert lexical_tokens("12/25/2003") == ["12/25/2003"]
    expected = ["8.5/10", "!", "7/10", "and"]
    assert lexical_tokens(review)[:4] == expected
    assert vectorizer("TF-IDF 2").build_tokenizer()(review)[:4] == expected
    if strategy == "aggressive":
        assert review.endswith("num stars.")


@pytest.mark.parametrize(
    ("raw", "expanded"),
    [
        ("Don't", "Do not"),
        ("isn't", "is not"),
        ("wasn’t", "was not"),
        ("can't", "can not"),
        ("won't", "will not"),
    ],
)
def test_contractions_and_stopword_negation(raw, expanded):
    assert clean(raw, "expand") == expanded
    tokens = lexical_tokens(expanded)
    assert "not" in stop_filter(tokens, "negation")
    assert "not" not in stop_filter(tokens, "standard")


def test_oov_measures_occurrences_and_reserved_unknowns():
    stats = token_statistics(
        [["good", "[UNK]"], []], [["good", "rare", "rare", "[UNK]"], []], "[UNK]"
    )
    assert stats["oov_count"] == 3
    assert stats["oov_rate"] == 0.75
    assert stats["documents_oov"] == 0.5
    assert stats["observed_oov_count"] == 2
    assert stats["observed_oov_rate"] == 0.5
    assert stats["unknown_count"] == 1
    assert stats["unknown_rate"] == 0.25
    assert token_statistics([[]], [[]])["oov_rate"] == 0


def test_collision_denominator_counts_original_types():
    rate, groups = collisions({"actors": "actor", "actor": "actor", "film": "film"})
    assert rate == pytest.approx(2 / 3)
    assert groups == {"actor": ["actors", "actor"]}
    assert collisions({}) == (0, {})


def test_grouped_cv_keeps_normalized_duplicates_together():
    frame = pd.DataFrame(
        {
            "text": [f"<br> review {i // 2}" for i in range(100)],
            "label": [i // 2 % 2 for i in range(100)],
        }
    )
    groups = frame.text.map(normalized_key)
    seen = []
    for train, valid in imdb_folds(frame):
        assert set(groups.iloc[train]).isdisjoint(groups.iloc[valid])
        seen.extend(valid)
    assert sorted(seen) == list(range(len(frame)))


def test_mutual_information_of_perfect_and_constant_indicators():
    scores = binary_mi(["film good", "film good", "film bad", "film bad"], [1, 1, 0, 0])
    assert scores["film"] == pytest.approx(0)
    assert scores["good"] == pytest.approx(np.log(2))


def test_pipeline_can_infer_unseen_or_empty_text():
    model = lexical_pipeline("TF-IDF 2")
    model.fit(["good movie"] * 4 + ["bad movie"] * 4, [1] * 4 + [0] * 4)
    vocabulary = model.steps[1][1].vocabulary_.copy()
    assert np.isfinite(model.decision_function(["never-seen token", "", "<br/>"])).all()
    assert model.steps[1][1].vocabulary_ == vocabulary


def test_word2vec_pooling_returns_zero_for_unknown_only_review():
    from preprocessing.text import Word2VecMean

    model = Word2VecMean(dimensions=8, min_count=1, epochs=2).fit(
        ["good movie", "bad movie"] * 4
    )
    vectors = model.transform(["good movie", "unseen", ""])
    assert vectors.shape == (3, 8)
    assert np.any(vectors[0])
    np.testing.assert_array_equal(vectors[1:], np.zeros((2, 8)))


def test_sparse_and_dense_geometry_share_the_same_definition():
    from scipy.sparse import csr_matrix
    from sklearn.preprocessing import normalize

    from preprocessing.text import matrix_stats, paired_cosine

    dense = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    matrix = csr_matrix(dense)
    assert matrix_stats(matrix)["sparsity"] == 0.5
    assert matrix_stats(dense)["nnz"] == 3
    for data in (dense, matrix):
        np.testing.assert_allclose(
            paired_cosine(normalize(data), [0, 0], [1, 2]), [2**-0.5, 0]
        )
