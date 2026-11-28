"""Nguồn dữ liệu công khai dùng trong book."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .config import CV_FOLDS, DATA_DIR, DATASET, RANDOM_STATE, DEVELOPMENT_FRACTION

WEATHER_URL = "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package"
IMDB_URL = "https://huggingface.co/datasets/stanfordnlp/imdb"


def weather_file():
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


def load_weather():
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


def partitions(frame):
    labeled = frame.dropna(subset=["RainTomorrow"]).sort_values("Date", kind="stable")
    boundary = labeled.Date.iloc[int(len(labeled) * DEVELOPMENT_FRACTION)]
    development = labeled[labeled.Date + pd.Timedelta(days=1) < boundary]
    return development, labeled[labeled.Date >= boundary]


def sample_rows(frame, size):
    return frame.sample(min(size, len(frame)), random_state=RANDOM_STATE).sort_values(
        "Date"
    )


def expanding(dates, splits=CV_FOLDS):
    days = np.sort(dates.unique())
    for past, future in TimeSeriesSplit(n_splits=splits, gap=1).split(days):
        train = np.flatnonzero(dates.isin(days[past]))
        valid = np.flatnonzero(dates.isin(days[future]))
        assert dates.iloc[train].max() + pd.Timedelta(days=1) < dates.iloc[valid].min()
        yield train, valid
