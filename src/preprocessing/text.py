"""Reusable transformations and evaluation for IMDb reviews."""

import html
import re
from collections import Counter
from functools import cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
from nltk.tokenize import TreebankWordTokenizer
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .config import (
    CV_FOLDS,
    DATA_DIR,
    IMDB_MAX_FEATURES,
    IMDB_MIN_DF,
    IMDB_SVM_C,
    IMDB_SVM_MAX_ITER,
    MINILM_CPU_BATCH_SIZE,
    MINILM_CUDA_BATCH_SIZE,
    RANDOM_STATE,
    WORD2VEC_DIMENSIONS,
    WORD2VEC_EPOCHS,
    WORD2VEC_MIN_COUNT,
    WORD2VEC_WINDOW,
)

LABELED_SPLITS = ("train", "test")
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DECIMAL_RATING_PATTERN = r"\b\d+\.\d+/\d+\b"
WORD_PATTERN = rf"(?u){DECIMAL_RATING_PATTERN}|\b\w+(?:['’/]\w+)*\b|[!?]"
WORD = re.compile(WORD_PATTERN)
TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*?)?\s*/?>")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
MENTION = re.compile(r"(?<![\w@])@\w+")
HASHTAG = re.compile(r"(?<!\w)#(\w+)")
NUMBER = re.compile(
    rf"(?P<rating>{DECIMAL_RATING_PATTERN})|(?<![\w/])\d+(?:[.,]\d+)?(?![\w/])"
)
NEGATION = frozenset(
    {
        "not",
        "no",
        "never",
        "nor",
        "neither",
        "cannot",
        "nothing",
        "nobody",
        "none",
        "nowhere",
        "without",
    }
)
TREEBANK = TreebankWordTokenizer()


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def expand_contractions(text: str) -> str:
    text = text.replace("’", "'")
    exceptions = {"can't": "can not", "won't": "will not", "shan't": "shall not"}
    text = re.sub(
        r"\b(?:can't|won't|shan't)\b",
        lambda m: exceptions[m[0].lower()],
        text,
        flags=re.IGNORECASE,
    )
    for suffix, expansion in (
        ("n't", " not"),
        ("'re", " are"),
        ("'ve", " have"),
        ("'ll", " will"),
        ("'m", " am"),
    ):
        text = re.sub(re.escape(suffix) + r"\b", expansion, text, flags=re.IGNORECASE)
    text = re.sub(r"\b(it|he|she|that|there)'s\b", r"\1 is", text, flags=re.IGNORECASE)
    return text


CLEANING_STEPS = (
    ("Lowercase", str.lower),
    ("Decode entities", html.unescape),
    ("Remove HTML", lambda s: TAG.sub(" ", s)),
    (
        "Remove URL",
        lambda s: URL.sub(
            lambda match: " " + "".join(re.findall(r"[!?]+$", match[0])), s
        ),
    ),
    ("Remove mention", lambda s: MENTION.sub(" ", s)),
    ("Unmark hashtag", lambda s: HASHTAG.sub(r"\1", s)),
    ("Expand contractions", expand_contractions),
    ("Filter symbols", lambda s: re.sub(r"[^\w\s!?./'’-]", " ", s)),
    ("Normalize numbers", lambda s: NUMBER.sub(lambda m: m["rating"] or " num ", s)),
    ("Normalize spaces", normalize_whitespace),
)


def clean(text: str, strategy: str = "minimal") -> str:
    """Normalize a review. Minimal keeps case, ratings and most punctuation."""
    if strategy == "raw":
        return text
    if strategy == "minimal" or strategy == "expand":
        value = normalize_whitespace(TAG.sub(" ", html.unescape(text)))
        return expand_contractions(value) if strategy == "expand" else value
    if strategy != "aggressive":
        raise ValueError(f"Unknown cleaning strategy {strategy}")
    for _, step in CLEANING_STEPS:
        text = step(text)
    return text


def lexical_tokens(text: str) -> list[str]:
    return WORD.findall(text)


def word_tokens(text: str) -> list[str]:
    return TREEBANK.tokenize(text)


def ensure_nltk(*resources: str) -> None:
    import nltk

    path = DATA_DIR / "raw" / "nltk"
    path.mkdir(parents=True, exist_ok=True)
    if str(path) not in nltk.data.path:
        nltk.data.path.insert(0, str(path))
    for name in resources:
        folder = "tokenizers" if name == "punkt_tab" else "corpora"
        if (
            not (path / folder / name).exists()
            and not (path / folder / f"{name}.zip").exists()
        ):
            nltk.download(name, download_dir=str(path), quiet=True, raise_on_error=True)


def normalized_key(text: str) -> str:
    """Canonical key for exact duplicates after markup, case and space normalization."""
    return normalize_whitespace(clean(text).casefold())


def imdb_folds(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group exact normalized duplicates to prevent same-review overlap in CV."""
    keys = frame.text.map(normalized_key)
    splitter = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(frame, frame.label, keys))
    for train, valid in folds:
        assert set(keys.iloc[train]).isdisjoint(keys.iloc[valid])
        assert len(set(frame.label.iloc[valid])) == 2
    return folds


def token_statistics(train, test, unknown: str | None = None) -> dict:
    """Separate unseen token occurrences from a tokenizer's emitted unknown sentinel."""
    vocab = {t for sequence in train for t in sequence}
    sizes = np.array([len(seq) for seq in test])
    counts = np.array([sum(t not in vocab for t in seq) for seq in test])
    unknown_count = (
        sum(seq.count(unknown) for seq in test) if unknown is not None else 0
    )
    # Preserve the inclusive OOV metric used by earlier callers.
    inclusive = (
        counts
        if unknown is None or unknown not in vocab
        else counts + np.array([seq.count(unknown) for seq in test])
    )
    return {
        "vocab": len(vocab),
        "mean_length": sizes.mean(),
        "median_length": float(np.median(sizes)),
        "oov_count": inclusive.sum(),
        "oov_rate": inclusive.sum() / max(1, sizes.sum()),
        "documents_oov": (inclusive > 0).mean(),
        "observed_oov_count": counts.sum(),
        "observed_oov_rate": counts.sum() / max(1, sizes.sum()),
        "unknown_count": unknown_count if unknown is not None else None,
        "unknown_rate": unknown_count / max(1, sizes.sum())
        if unknown is not None
        else None,
        "lengths": sizes,
    }


def stop_filter(tokens: list[str], policy: str) -> list[str]:
    if policy == "none":
        return tokens
    stop = ENGLISH_STOP_WORDS | {"no", "not", "never", "nor"}
    if policy == "negation":
        stop = stop - NEGATION
    elif policy != "standard":
        raise ValueError(f"Unknown stopword policy {policy}")
    return [word for word in tokens if word.casefold() not in stop]


@cache
def morphology(method: str):
    from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer

    if method == "porter":
        return PorterStemmer().stem
    if method == "snowball":
        return SnowballStemmer("english").stem
    if method == "wordnet":
        ensure_nltk("wordnet")
        return WordNetLemmatizer().lemmatize
    if method == "none":
        return str
    raise ValueError(f"Unknown morphology {method}")


def collisions(mapping: dict[str, str]) -> tuple[float, dict[str, list[str]]]:
    """Count original types in many-to-one groups and return those groups."""
    groups = {}
    for original, transformed in mapping.items():
        groups.setdefault(transformed, []).append(original)
    repeated = {root: words for root, words in groups.items() if len(words) > 1}
    return sum(map(len, repeated.values())) / max(1, len(mapping)), repeated


def binary_mi(documents, labels) -> pd.Series:
    """Estimate mutual information in nats from binary term presence and binary labels."""
    vectorizer = CountVectorizer(binary=True, token_pattern=WORD_PATTERN)
    matrix = vectorizer.fit_transform(documents).tocsc()
    y = np.asarray(labels, dtype=int)
    pos = np.asarray(matrix.T @ y).ravel()
    neg = np.diff(matrix.indptr) - pos
    scores = [
        mutual_info_score(
            None, None, contingency=[[len(y) - y.sum() - a, y.sum() - b], [a, b]]
        )
        for a, b in zip(neg, pos)
    ]
    return pd.Series(scores, index=vectorizer.get_feature_names_out(), name="MI_nats")


def classification_metrics(y, prediction, decision=None) -> dict:
    result = {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction),
        "f1": f1_score(y, prediction),
        "macro_f1": f1_score(y, prediction, average="macro"),
    }
    if decision is not None:
        result["auc"] = roc_auc_score(y, decision)
    return result


def vectorizer(kind: str, max_features: int = IMDB_MAX_FEATURES):
    options = {
        "token_pattern": WORD_PATTERN,
        "min_df": IMDB_MIN_DF,
        "max_features": max_features,
        "dtype": np.float32,
    }
    if kind == "BoW":
        return CountVectorizer(**options)
    return TfidfVectorizer(**options, ngram_range=(1, int(kind[-1])), sublinear_tf=True)


def cbow_windows(reviews, window):
    """Return windows whose centers and at least one neighbor have a vocabulary ID."""
    # Zero padding between reviews blocks context from crossing a review boundary.
    stream = np.zeros(
        sum(len(review) + window for review in reviews) + window, np.int32
    )
    offset = window
    for review in reviews:
        stream[offset : offset + len(review)] = review
        offset += len(review) + window
    width = 2 * window + 1
    if stream.size < width:
        return np.empty((0, width), dtype=stream.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(stream, width)
    valid = (windows[:, window] != 0) & (np.count_nonzero(windows, axis=1) > 1)
    return windows[valid]


class Word2VecMean(BaseEstimator, TransformerMixin):
    """Train CBOW with negative sampling and mean-pool its input embeddings."""

    def __init__(
        self,
        dimensions=WORD2VEC_DIMENSIONS,
        window=WORD2VEC_WINDOW,
        min_count=WORD2VEC_MIN_COUNT,
        epochs=WORD2VEC_EPOCHS,
    ):
        self.dimensions = dimensions
        self.window = window
        self.min_count = min_count
        self.epochs = epochs

    def fit(self, X, y=None):
        import torch
        from torch import nn
        from torch.nn import functional as F

        if min(self.dimensions, self.window, self.min_count, self.epochs) < 1:
            raise ValueError("CBOW parameters must be positive")
        tokens = [lexical_tokens(text.lower()) for text in X]
        counts = Counter(token for review in tokens for token in review)
        words = [
            word for word, count in counts.most_common() if count >= self.min_count
        ]
        self.vocabulary_ = {word: i for i, word in enumerate(words, start=1)}
        self.vectors_ = np.zeros((len(words) + 1, self.dimensions), dtype=np.float32)
        if len(words) < 2:
            return self

        encoded = [
            np.array([self.vocabulary_.get(w, 0) for w in review], np.int32)
            for review in tokens
        ]
        frequencies = np.array([counts[w] for w in words], dtype=float)
        relative = frequencies / frequencies.sum()
        keep = np.r_[
            1, np.minimum(1, (np.sqrt(relative / 0.001) + 1) * 0.001 / relative)
        ]
        cumulative = np.r_[0, np.cumsum(frequencies**0.75)]
        cumulative /= cumulative[-1]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_ = device.type
        rng = np.random.default_rng(RANDOM_STATE)
        rng_torch = torch.Generator(device=device).manual_seed(RANDOM_STATE)
        cdf = torch.as_tensor(cumulative, device=device, dtype=torch.float64)
        initial = rng.uniform(-0.5, 0.5, self.vectors_.shape).astype(np.float32)
        initial /= self.dimensions
        initial[0] = 0
        inputs = nn.Embedding.from_pretrained(
            torch.from_numpy(initial).to(device),
            freeze=False,
            padding_idx=0,
            sparse=True,
        )
        outputs = nn.Embedding.from_pretrained(
            torch.zeros_like(inputs.weight), freeze=False, padding_idx=0, sparse=True
        )
        optimizer = torch.optim.SGD([inputs.weight, outputs.weight], lr=0.025)
        context_indices = [i for i in range(2 * self.window + 1) if i != self.window]
        batch_size = 1024

        for epoch in range(self.epochs):
            sampled = [row[rng.random(len(row)) < keep[row]] for row in encoded]
            windows = cbow_windows(sampled, self.window)
            if len(windows) == 0:
                continue
            permutation = rng.permutation(len(windows))
            optimizer.param_groups[0]["lr"] = 0.025 * (1 - 0.9 * epoch / self.epochs)
            for start in range(0, len(windows), batch_size):
                batch = torch.as_tensor(
                    windows[permutation[start : start + batch_size]],
                    device=device,
                    dtype=torch.long,
                )
                context, center = batch[:, context_indices], batch[:, self.window]
                pooled = inputs(context).sum(dim=1) / (context != 0).sum(
                    dim=1, keepdim=True
                )
                # Draw from freq**0.75 conditional on excluding the true center.
                left, right = cdf[center - 1, None], cdf[center, None]
                draw = torch.rand(
                    (len(batch), 5), generator=rng_torch, device=device, dtype=cdf.dtype
                ) * (1 - (right - left))
                draw = draw + (draw >= left) * (right - left)
                negatives = torch.searchsorted(cdf[1:], draw, right=True) + 1
                positive = (outputs(center) * pooled).sum(dim=1)
                negative = (outputs(negatives) * pooled[:, None]).sum(dim=2)
                loss = -(F.logsigmoid(positive).sum() + F.logsigmoid(-negative).sum())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        # If every epoch was empty, the input embeddings still have their initial weights.
        self.vectors_ = inputs.weight.detach().cpu().numpy()
        return self

    def transform(self, X):
        matrix = np.zeros((len(X), self.dimensions), np.float32)
        for i, text in enumerate(X):
            indices = [
                self.vocabulary_[token]
                for token in lexical_tokens(text.lower())
                if token in self.vocabulary_
            ]
            if indices:
                matrix[i] = self.vectors_[indices].mean(axis=0)
        return matrix

    def most_similar(self, word, topn=5):
        index = self.vocabulary_[word]
        norm = np.linalg.norm(self.vectors_, axis=1)
        dot = self.vectors_ @ self.vectors_[index]
        denominator = norm * norm[index]
        scores = np.divide(
            dot, denominator, out=np.zeros_like(dot), where=denominator > 0
        )
        scores[[0, index]] = -np.inf
        words = list(self.vocabulary_)
        order = np.argsort(-scores, kind="stable")[: min(topn, len(words) - 1)]
        return [(words[i - 1], float(scores[i])) for i in order]


class ReviewCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean(t) for t in X]


def lexical_pipeline(kind: str):
    representation = Word2VecMean() if kind == "Word2Vec" else vectorizer(kind)
    return make_pipeline(ReviewCleaner(), representation, sentiment_classifier(kind))


def sentiment_classifier(kind: str) -> LinearSVC:
    """Use the primal solver for unnormalized BoW to reach the same loss tolerance."""
    return LinearSVC(
        C=IMDB_SVM_C,
        random_state=RANDOM_STATE,
        dual=False if kind == "BoW" else "auto",
        max_iter=IMDB_SVM_MAX_ITER,
    )


class MiniLM:
    """Frozen Sentence Transformer with a content and revision keyed embedding cache."""

    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        torch.manual_seed(RANDOM_STATE)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device=self.device,
            cache_folder=str(DATA_DIR / "raw" / "models"),
            model_kwargs={"use_safetensors": True},
        )
        if self.device == "cuda":
            self.model.half()

    def encode(
        self, documents, cache: bool = False
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return embedding rows, untruncated token lengths and cold encoding seconds."""
        texts = [clean(document) for document in documents]
        key = sha256()
        key.update(
            f"{MODEL_REVISION}|{self.device}|{self.model.max_seq_length}|minimal-v1".encode()
        )
        for text in texts:
            payload = text.encode()
            key.update(len(payload).to_bytes(8, "little"))
            key.update(payload)
        path = DATA_DIR / "processed" / f"minilm-{key.hexdigest()}.npz"
        if cache and path.exists():
            with np.load(path) as saved:
                return saved["vectors"], saved["lengths"], float(saved["seconds"])
        start = perf_counter()
        max_length = self.model.max_seq_length
        tokenizer = self.model.tokenizer
        lengths = np.array(
            [
                len(ids)
                for offset in range(0, len(texts), 256)
                for ids in tokenizer(
                    texts[offset : offset + 256], truncation=False, verbose=False
                )["input_ids"]
            ]
        )
        vectors = self.model.encode(
            texts,
            batch_size=MINILM_CUDA_BATCH_SIZE
            if self.device == "cuda"
            else MINILM_CPU_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        vectors = vectors.astype(np.float32)
        seconds = perf_counter() - start
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                dir=path.parent, delete=False, suffix=".npz"
            ) as temp:
                temporary = Path(temp.name)
            try:
                np.savez_compressed(
                    temporary, vectors=vectors, lengths=lengths, seconds=seconds
                )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        assert max_length > 0
        return vectors, lengths, seconds


def matrix_stats(matrix) -> dict:
    if sparse.issparse(matrix):
        nonzero = matrix.count_nonzero()
        size = sum(a.nbytes for a in (matrix.data, matrix.indices, matrix.indptr))
    else:
        nonzero = np.count_nonzero(matrix)
        size = matrix.nbytes
    return {
        "dimension": matrix.shape[1],
        "nnz": nonzero,
        "sparsity": 1 - nonzero / np.prod(matrix.shape),
        "MiB": size / 2**20,
    }


def paired_cosine(normalized, left, right):
    a, b = normalized[left], normalized[right]
    return (
        np.asarray(a.multiply(b).sum(axis=1)).ravel()
        if sparse.issparse(a)
        else (a * b).sum(axis=1)
    )
