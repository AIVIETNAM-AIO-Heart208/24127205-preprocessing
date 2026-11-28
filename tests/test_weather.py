"""Regression tests for WeatherAUS statistics and fit boundaries."""

import numpy as np
import pandas as pd
import pytest

from preprocessing.data import expanding, partitions
from preprocessing.weather import WeatherEncoder, little_mcar


def test_partitions_keep_whole_days_and_exclude_label_gap():
    days = pd.date_range("2021-01-01", periods=15)
    frame = pd.DataFrame({"Date": days.repeat(2), "RainTomorrow": ["Yes", "No"] * 15})
    frame.loc[0, "RainTomorrow"] = None
    development, test = partitions(frame.sample(frac=1, random_state=42))
    assert development.RainTomorrow.notna().all()
    assert set(development.Date).isdisjoint(test.Date)
    assert development.Date.max() + pd.Timedelta(days=1) < test.Date.min()
    assert test.groupby("Date").size().eq(2).all()


def test_ordinal_and_imputation_stay_fitted_to_training():
    train = pd.DataFrame({"Rainfall": [0.0, 4.0, np.nan], "Location": ["A", "B", "A"]})
    encoder = WeatherEncoder().fit(train)
    result = encoder.transform(
        pd.DataFrame({"Rainfall": [np.nan, 100.0], "Location": ["C", "A"]})
    )
    assert encoder.imputer_.statistics_.tolist() == [2.0]
    assert result[0].tolist() == [0.0, -1.0]
    assert result[1, 0] > 10


def test_temporal_training_target_encoding_excludes_own_and_future_labels():
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2022-01-01", periods=61),
            "Rainfall": np.arange(61),
            "Location": ["A"] * 61,
        }
    )
    labels = np.arange(61) % 2
    folds = list(expanding(frame.Date))
    for train, valid in folds:
        assert (
            frame.Date.iloc[train].max() + pd.Timedelta(days=1)
            < frame.Date.iloc[valid].min()
        )
    changed = labels.copy()
    _, newest = folds[-1]
    changed[newest] = 1 - changed[newest]
    before = WeatherEncoder("target").fit_transform(frame, labels)
    after = WeatherEncoder("target").fit_transform(frame, changed)
    np.testing.assert_array_equal(before, after)
    train, valid = folds[0]
    np.testing.assert_allclose(before[valid, -1], labels[train].mean())


def test_little_is_invariant_to_change_of_units():
    data = pd.DataFrame(
        {"a": [1, 4, 2, 3, 2, 6, np.nan, 7], "b": [1, 2, 5, 4, 7, 3, 9, np.nan]}
    )
    expected = little_mcar(data)
    altered = little_mcar(data.assign(a=data.a * 100 + 32))
    assert expected["df"] == 2
    assert expected["statistic"] == pytest.approx(altered["statistic"])
    with pytest.raises(ValueError, match="variation"):
        little_mcar(data.assign(a=1))
