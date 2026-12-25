"""Hybrid evidence retrieval for CareMaize (Architecture Spec §2, component 4).

BM25 keyword retrieval implemented locally (stdlib only, runs offline) plus an
optional embedding hook for a local free embedding model. No network calls, no
API keys. Disease/geography metadata filtering is applied before ranking so
geographically inapplicable evidence can be excluded or flagged by the caller.

Scores: BM25 (Okapi, k1=1.5, b=0.75). If an embedder callable is supplied,
dense cosine scores are min-max normalised over the candidate set and fused
with normalised BM25 via reciprocal-rank fusion (RRF, k=60) — rank fusion
avoids assuming score scales are comparable.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .schemas import EvidencePassage

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GEO_BROADER = {
    "tanzania": {"east africa", "sub-saharan africa", "africa"},
    "kenya": {"east africa", "sub-saharan africa", "africa"},
    "uganda": {"east africa", "sub-saharan africa", "africa"},
    "rwanda": {"east africa", "sub-saharan africa", "africa"},
    "east africa": {"sub-saharan africa", "africa"},
    "malawi": {"sub-saharan africa", "africa"},
}
_STOPWORDS = frozenset(
    "a an and are as at be by for from in is it of on or that the to with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class RetrievalResult:
    passage: EvidencePassage
    score: float
    bm25_score: float
    dense_score: float | None = None


def load_kb(path: str | Path) -> list[EvidencePassage]:
    """Load kb_passages.jsonl into EvidencePassage objects."""
    passages: list[EvidencePassage] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            passages.append(
                EvidencePassage(
                    passage_id=row["passage_id"],
                    source_id=row["source_id"],
                    publisher=row["publisher"],
                    url=row["url"],
                    text=row["text"],
                    retrieved_date=row["retrieved_date"],
                    source_title=row.get("title"),
                    publication_date=row.get("publication_date"),
                    geography_scope=list(row.get("geography_scope", [])),
                    diseases=list(row.get("diseases", [])),
                    licence_note=row.get("licence"),
                    is_product_label_or_regulator=bool(
                        row.get("is_product_label_or_regulator", False)
                    ),
                )
            )
    return passages


class HybridRetriever:
    """BM25 (+ optional dense) retrieval over a fixed passage collection.

    embedder: optional callable mapping a list of texts to a list of vectors
    (list[float] each), e.g. a local free embedding model. It is only called
    when provided; the BM25 path needs no model and no network.
    """

    def __init__(
        self,
        passages: Sequence[EvidencePassage],
        embedder: Callable[[list[str]], list[Sequence[float]]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.embedder = embedder
        self._doc_tokens = [tokenize(p.text) for p in self.passages]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        self._doc_len = [len(toks) for toks in self._doc_tokens]
        self._avg_len = (
            sum(self._doc_len) / len(self._doc_len) if self._doc_len else 0.0
        )
        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            df.update(set(toks))
        n = len(self.passages)
        self._idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self._doc_vectors: list[Sequence[float]] | None = None
        if embedder is not None and self.passages:
            self._doc_vectors = embedder([p.text for p in self.passages])

    def _bm25(self, query_tokens: list[str], idx: int) -> float:
        tf = self._doc_tf[idx]
        dl = self._doc_len[idx]
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / (self._avg_len or 1.0))
            score += idf * freq * (self.k1 + 1.0) / denom
        return score

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    def _passes_filters(
        self,
        passage: EvidencePassage,
        diseases: Iterable[str] | None,
        geography: str | None,
        include_unspecified_geography: bool,
    ) -> bool:
        if diseases:
            wanted = {d.lower() for d in diseases}
            have = {d.lower() for d in passage.diseases}
            # "general" passages apply to any disease query.
            if not (wanted & have) and "general" not in have:
                return False
        if geography:
            scope = {g.lower() for g in passage.geography_scope}
            if not scope:
                return include_unspecified_geography
            # Exact scope, global scope, or a broader region containing the
            # query geography (Tanzania -> East Africa -> sub-Saharan Africa).
            broader = _GEO_BROADER.get(geography.lower(), set())
            if not (scope & ({geography.lower(), "global"} | broader)):
                return False
        return True

    def search(
        self,
        query: str,
        top_k: int = 5,
        diseases: Iterable[str] | None = None,
        geography: str | None = None,
        include_unspecified_geography: bool = True,
    ) -> list[RetrievalResult]:
        candidates = [
            i
            for i, p in enumerate(self.passages)
            if self._passes_filters(
                p, diseases, geography, include_unspecified_geography
            )
        ]
        if not candidates or top_k <= 0:
            return []
        query_tokens = tokenize(query)
        bm25 = {i: self._bm25(query_tokens, i) for i in candidates}

        dense: dict[int, float] | None = None
        if self.embedder is not None and self._doc_vectors is not None:
            qvec = self.embedder([query])[0]
            dense = {
                i: self._cosine(qvec, self._doc_vectors[i]) for i in candidates
            }

        if dense is None:
            ranked = sorted(candidates, key=lambda i: bm25[i], reverse=True)
            return [
                RetrievalResult(self.passages[i], bm25[i], bm25[i])
                for i in ranked[:top_k]
                if bm25[i] > 0.0
            ]

        # Reciprocal-rank fusion of BM25 and dense rankings.
        def ranks(scores: dict[int, float]) -> dict[int, int]:
            order = sorted(candidates, key=lambda i: scores[i], reverse=True)
            return {idx: rank + 1 for rank, idx in enumerate(order)}

        bm25_rank, dense_rank = ranks(bm25), ranks(dense)
        fused = {
            i: 1.0 / (60 + bm25_rank[i]) + 1.0 / (60 + dense_rank[i])
            for i in candidates
        }
        ranked = sorted(candidates, key=lambda i: fused[i], reverse=True)
        return [
            RetrievalResult(self.passages[i], fused[i], bm25[i], dense[i])
            for i in ranked[:top_k]
        ]
