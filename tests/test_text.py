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
