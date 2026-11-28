"""Nguồn dữ liệu công khai dùng trong book."""

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .config import CV_FOLDS, DATA_DIR, DATASET, DEVELOPMENT_FRACTION, RANDOM_STATE

WEATHER_URL = "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package"
IMDB_URL = "https://huggingface.co/datasets/stanfordnlp/imdb"
IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"


def load_imdb(split: str) -> pd.DataFrame:
    """Load one official labeled split from the pinned Hugging Face revision."""
    if split not in {"train", "test"}:
        raise ValueError("IMDb split must be train or test")
    from datasets import load_dataset

    dataset = load_dataset(
        "stanfordnlp/imdb",
        split=split,
        revision=IMDB_REVISION,
        token=False,
        cache_dir=str(DATA_DIR / "raw" / "huggingface"),
    )
    if len(dataset) != 25_000 or dataset.features["label"].names != ["neg", "pos"]:
        raise ValueError("Unexpected IMDb split size or label schema")
    frame = dataset.to_pandas()
    if frame.text.isna().any() or set(frame.label) != {0, 1}:
        raise ValueError("Expected non-null reviews and binary IMDb labels")
    return frame


def weather_file() -> Path:
    """Cache the public Kaggle CSV, publishing only a complete download."""
    path = DATA_DIR / "raw" / "weatherAUS.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            archive = Path(tmp) / "dataset.zip"
            urlretrieve(
                f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}", archive
            )
            extracted = Path(tmp) / path.name
            with (
                ZipFile(archive) as zipped,
                zipped.open(path.name) as src,
                extracted.open("wb") as dst,
            ):
                copyfileobj(src, dst)
            extracted.replace(path)
    return path


def load_weather() -> pd.DataFrame:
    """Load the checksum-verified CSV and validate the date and label fields."""
    path = weather_file()
    expected_digest = "573fd715cd69fcacc4df32024d823b450ae3edaae7e8ff2eeb623adbed424014"
    if sha256(path.read_bytes()).hexdigest() != expected_digest:
        raise ValueError(
            "WeatherAUS revision differs from the reference experiment. Verify the CSV source."
        )
    frame = pd.read_csv(path, parse_dates=["Date"])
    labels = set(frame.RainTomorrow.dropna().unique())
    if labels != {"Yes", "No"} or frame.Date.isna().any():
        raise ValueError("Unexpected WeatherAUS dates or labels")
    return frame


def partitions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labeled rows by observation day with a one-day label embargo."""
    labeled = frame.dropna(subset=["RainTomorrow"]).sort_values("Date", kind="stable")
    if labeled.empty:
        raise ValueError("WeatherAUS partitioning requires labeled rows")
    boundary = labeled.Date.iloc[int(len(labeled) * DEVELOPMENT_FRACTION)]
    development = labeled[labeled.Date + pd.Timedelta(days=1) < boundary]
    return development, labeled[labeled.Date >= boundary]


def sample_rows(frame: pd.DataFrame, size: int) -> pd.DataFrame:
    """Take a seeded sample and restore date ordering for temporal comparisons."""
    return frame.sample(min(size, len(frame)), random_state=RANDOM_STATE).sort_values(
        "Date"
    )


def expanding(
    dates: pd.Series, splits: int = CV_FOLDS
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield positional splits grouped by date with a one-observed-day gap."""
    days = np.sort(dates.unique())
    for past, future in TimeSeriesSplit(n_splits=splits, gap=1).split(days):
        train = np.flatnonzero(dates.isin(days[past]))
        valid = np.flatnonzero(dates.isin(days[future]))
        if dates.iloc[train].max() + pd.Timedelta(days=1) >= dates.iloc[valid].min():
            raise ValueError(
                "Temporal folds require at least one calendar day between train and validation"
            )
        yield train, valid
