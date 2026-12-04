"""Bounded lexical and dense search over source passages."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any

from athena_verify.models import EvidenceRetrievalConfig, SupportingSpan
from athena_verify.parser import split_sentences

_WORD = re.compile(r"\w+", re.UNICODE)
_ADJOINED = re.compile(r"(?<=[a-z][.!?])(?=[A-Z][a-z])")
_COMMON = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "to",
        "by",
        "for",
        "was",
        "were",
        "is",
        "are",
        "did",
        "do",
        "does",
        "and",
        "or",
        "it",
        "that",
    ]
)


def terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _COMMON


@dataclass(frozen=True)
class Premise:
    text: str
    spans: tuple[SupportingSpan, ...]


@dataclass(frozen=True)
class Retrieval:
    support: tuple[int, ...]
    contradiction: tuple[int, ...]

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys((*self.support, *self.contradiction)))


def source_passages(chunks: list[str], max_chars: int) -> list[Premise]:
    """Use source sentences without changing original character positions."""
    passages = []
    for chunk_idx, chunk in enumerate(chunks):
        cursor = 0
        # Some sources concatenate documents directly after terminal punctuation.
        for block in _ADJOINED.split(chunk):
            for sentence in split_sentences(block):
                start = chunk.index(sentence, cursor)
                cursor = start + len(sentence)
                end = cursor
                while start < end:
                    stop = min(start + max_chars, end)
                    if stop < end:
                        space = chunk.rfind(" ", start + max_chars // 2, stop)
                        if space != -1:
                            stop = space
                    text = chunk[start:stop].rstrip()
                    if text:
                        span = SupportingSpan(
                            chunk_idx=chunk_idx, start=start, end=start + len(text), text=text
                        )
                        passages.append(Premise(text, (span,)))
                    start = stop
                    while start < end and chunk[start].isspace():
                        start += 1
    return passages


class BM25:
    """Small in-memory BM25 index with corpus-local document statistics."""

    def __init__(self, documents: tuple[str, ...]) -> None:
        self.counts = [Counter(_WORD.findall(document.casefold())) for document in documents]
        self.lengths = [sum(counts.values()) for counts in self.counts]
        self.average = max(sum(self.lengths) / max(len(documents), 1), 1.0)
        frequency = Counter(token for counts in self.counts for token in counts)
        self.idf = {
            token: math.log1p((len(documents) - freq + 0.5) / (freq + 0.5))
            for token, freq in frequency.items()
        }

    def score(self, query: str) -> list[float]:
        tokens = terms(query)
        scores = []
        for counts, size in zip(self.counts, self.lengths, strict=True):
            norm = 1.2 * (0.25 + 0.75 * size / self.average)
            scores.append(
                sum(
                    self.idf[token] * counts[token] * 2.2 / (counts[token] + norm)
                    for token in tokens
                    if token in counts
                )
            )
        return scores


@lru_cache(maxsize=32)
def _cached_bm25(documents: tuple[str, ...]) -> BM25:
    return BM25(documents)


@lru_cache(maxsize=4)
def _encoder(name: str, revision: str | None) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, revision=revision, device="cpu")


def _encode(name: str, revision: str | None, texts: tuple[str, ...]) -> Any:
    return _encoder(name, revision).encode(
        list(texts),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


@lru_cache(maxsize=32)
def _cached_embeddings(name: str, revision: str | None, texts: tuple[str, ...]) -> Any:
    return _encode(name, revision, texts)


def _can_cache(documents: tuple[str, ...], config: EvidenceRetrievalConfig) -> bool:
    return config.cache_embeddings and len(documents) <= 512 and sum(map(len, documents)) <= 256_000


def _dense_scores(
    documents: tuple[str, ...], queries: tuple[str, ...], config: EvidenceRetrievalConfig
) -> list[list[float]]:
    embed = _cached_embeddings if _can_cache(documents, config) else _encode
    document_vectors = embed(config.embedding_model, config.embedding_revision, documents)
    query_vectors = _encode(config.embedding_model, config.embedding_revision, queries)
    scores: list[list[float]] = (query_vectors @ document_vectors.T).tolist()
    return scores


def _order(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))


def _fuse(lexical: list[float], dense: list[float], weight: float) -> list[int]:
    peak = max(lexical) or 1.0
    return _order(
        [
            (1 - weight) * sparse / peak + weight * (similarity + 1) / 2
            for sparse, similarity in zip(lexical, dense, strict=True)
        ]
    )


def retrieve(
    passages: list[Premise], claims: list[str], question: str, config: EvidenceRetrievalConfig
) -> list[Retrieval]:
    if not passages:
        return [Retrieval((), ()) for _ in claims]
    if not claims:
        return []
    documents = tuple(p.text for p in passages)
    support_queries = tuple(claims)
    # A question often supplies the relation and its subject without the proposed
    # value. Searching that frame independently can recover competing values.
    probes = tuple(
        question.strip().rstrip("?") or re.sub(r"\b\d+(?:[.,]\d+)*\b", "", claim)
        for claim in claims
    )
    queries = tuple(dict.fromkeys((*support_queries, *probes)))
    lexical = {}
    if config.method != "dense":
        index = _cached_bm25(documents) if _can_cache(documents, config) else BM25(documents)
        lexical = {query: index.score(query) for query in queries}
    dense = {}
    if config.method != "bm25":
        dense = dict(zip(queries, _dense_scores(documents, queries, config), strict=True))

    def ordered(query: str) -> list[int]:
        if config.method == "bm25":
            return _order(lexical[query])
        if config.method == "dense":
            return _order(dense[query])
        return _fuse(lexical[query], dense[query], config.dense_weight)

    return [
        Retrieval(
            tuple(ordered(claim)[: config.top_k]),
            tuple(ordered(probe)[: config.contradiction_k]) if config.contradiction_k else (),
        )
        for claim, probe in zip(support_queries, probes, strict=True)
    ]


def bundles(
    passages: list[Premise], indices: tuple[int, ...], query: str, config: EvidenceRetrievalConfig
) -> list[Premise]:
    if not config.max_bundles:
        return []
    # Cap the search even when the caller increases top_k substantially.
    indices = indices[:8]
    wanted = terms(query)
    coverage = {idx: wanted & terms(passages[idx].text) for idx in indices}
    ranked = []
    for size in range(2, config.max_bundle_members + 1):
        for group in combinations(indices, size):
            texts = [passages[idx].text for idx in group]
            if len(set(texts)) != size or sum(map(len, texts)) + size - 1 > config.max_bundle_chars:
                continue
            covered = set().union(*(coverage[idx] for idx in group))
            gain = len(covered) - max(len(coverage[idx]) for idx in group)
            score = (gain, len(covered), -size, -sum(indices.index(idx) for idx in group))
            ranked.append((score, group))
    results = []
    for _, group in sorted(ranked, reverse=True)[: config.max_bundles]:
        ordered = [passages[idx] for idx in sorted(group)]
        results.append(
            Premise(
                "\n".join(p.text for p in ordered), tuple(span for p in ordered for span in p.spans)
            )
        )
    return results
