"""Text -> vector. Two interchangeable embedders:

* HashingEmbedder  - zero downloads. Stemmed unigram+bigram feature hashing with
                     IDF weighting. Good for a demo / small policy sets, but it
                     matches words, not meaning.
* FastEmbedEmbedder - real semantic embeddings via ONNX (`pip install fastembed`).
                     Recommended for production; set EMBEDDER=fastembed.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an the and or but if then so of to in on at by for with from as is are was were be been being
    do does did done have has had having i me my we our you your it its this that these those there
    what which who whom how when where why can could should would will shall may might must not no
    yes about into over under than too very just also any some all each per via up out off again
    please hi hello hey thanks thank
    long take takes taking taken much many get gets got make makes need want like know tell give let""".split()
)


def _stem(word: str) -> str:
    """Very light stemmer: refunds/refunded -> refund, phones -> phone, shipping/shipped -> ship."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"  # policies -> policy
    elif len(word) > 4 and word.endswith(("sses", "xes", "zes", "ches", "shes")):
        word = word[:-2]  # addresses -> address
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]  # phones -> phone, days -> day
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]  # shipp -> ship, cancell -> cancel (applied to every word, so forms still match)
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case, drop stop-words, light stemming. Used by the hash embedder
    and by the offline mock LLM."""
    words = _TOKEN_RE.findall(text.lower())
    return [_stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...  # documents
    def encode_query(self, texts: list[str]) -> np.ndarray: ...  # customer questions
    def get_state(self) -> dict[str, np.ndarray]: ...
    def set_state(self, state: dict[str, np.ndarray]) -> None: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


class HashingEmbedder:
    name = "hash"

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.idf = np.ones(dim, dtype="float32")

    def _features(self, text: str) -> dict[int, float]:
        toks = tokenize(text)
        counts: dict[int, float] = {}
        for tok in toks:
            idx = zlib.crc32(tok.encode()) % self.dim
            counts[idx] = counts.get(idx, 0.0) + 1.0
        for a, b in zip(toks, toks[1:]):
            idx = zlib.crc32(f"{a}_{b}".encode()) % self.dim
            counts[idx] = counts.get(idx, 0.0) + 0.5
        return counts

    def fit(self, texts: list[str]) -> None:
        df = np.zeros(self.dim, dtype="float32")
        for t in texts:
            for idx in self._features(t):
                df[idx] += 1.0
        n = len(texts)
        self.idf = (np.log((n + 1) / (df + 1)) + 1.0).astype("float32")

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for idx, count in self._features(text).items():
                tf = 1.0 + math.log(count) if count >= 1 else count  # sub-linear term frequency
                mat[row, idx] = tf * self.idf[idx]
        return _l2_normalize(mat)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def get_state(self) -> dict[str, np.ndarray]:
        return {"idf": self.idf}

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        self.idf = state["idf"].astype("float32")


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model_name: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "EMBEDDER=fastembed needs the optional package: pip install fastembed"
            ) from exc
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._model.embed(texts)), dtype="float32")
        return _l2_normalize(vecs)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        # bge-style models expect a query prefix, which fastembed adds in query_embed().
        vecs = np.array(list(self._model.query_embed(texts)), dtype="float32")
        return _l2_normalize(vecs)

    def get_state(self) -> dict[str, np.ndarray]:
        return {}

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        return None


def make_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hash":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown EMBEDDER '{kind}' (use 'hash' or 'fastembed')")
