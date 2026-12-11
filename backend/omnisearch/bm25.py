"""Lexical retrieval: an in-process Okapi BM25 index and an OpenSearch adapter.

Both expose the same interface so the engine does not care which one is live.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Protocol

from .text import tokenize


class LexicalIndex(Protocol):
    def add(self, items: Iterable[tuple[str, str]]) -> None: ...
    def remove(self, ids: Iterable[str]) -> None: ...
    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]: ...
    def __len__(self) -> int: ...


class BM25Index:
    """Okapi BM25 with an inverted index.

    score(q, d) = sum_t idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))       (the non-negative Lucene variant)
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)  # term -> {doc: tf}
        self.doc_len: dict[str, int] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    def add(self, items: Iterable[tuple[str, str]]) -> None:
        for doc_id, text in items:
            if doc_id in self.doc_len:
                self.remove([doc_id])
            tf = Counter(tokenize(text))
            for term, n in tf.items():
                self.postings[term][doc_id] = n
            length = sum(tf.values())
            self.doc_len[doc_id] = length
            self._total_len += length

    def remove(self, ids: Iterable[str]) -> None:
        ids = set(ids) & self.doc_len.keys()
        if not ids:
            return
        for term in list(self.postings):
            plist = self.postings[term]
            for d in ids & plist.keys():
                del plist[d]
            if not plist:
                del self.postings[term]
        for d in ids:
            self._total_len -= self.doc_len.pop(d)

    def idf(self, term: str) -> float:
        n = len(self.doc_len)
        df = len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self.doc_len:
            return []
        avgdl = self._total_len / len(self.doc_len) or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for doc_id, tf in plist.items():
                if allowed is not None and doc_id not in allowed:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


class OpenSearchIndex:
    """BM25 served by OpenSearch / Elasticsearch (both default to BM25 similarity)."""

    def __init__(self, url: str, index: str = "omnisearch_chunks"):
        from opensearchpy import OpenSearch, helpers  # imported lazily: optional dependency

        self._helpers = helpers
        self.client = OpenSearch(url, timeout=30)
        self.index = index
        if not self.client.indices.exists(index=index):
            self.client.indices.create(
                index=index,
                body={
                    "settings": {"index": {"similarity": {"default": {"type": "BM25", "k1": 1.2, "b": 0.75}}}},
                    "mappings": {"properties": {"text": {"type": "text", "analyzer": "english"}}},
                },
            )

    def __len__(self) -> int:
        return int(self.client.count(index=self.index)["count"])

    def add(self, items: Iterable[tuple[str, str]]) -> None:
        actions = ({"_index": self.index, "_id": i, "_source": {"text": t}} for i, t in items)
        self._helpers.bulk(self.client, actions, refresh=True)

    def remove(self, ids: Iterable[str]) -> None:
        actions = ({"_op_type": "delete", "_index": self.index, "_id": i} for i in ids)
        self._helpers.bulk(self.client, actions, refresh=True, raise_on_error=False)

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        # Filtering by a possibly huge id list is expensive server-side; oversample and filter here.
        size = k if allowed is None else k * 5
        res = self.client.search(index=self.index, body={"query": {"match": {"text": query}}, "size": size})
        hits = [(h["_id"], float(h["_score"])) for h in res["hits"]["hits"]]
        if allowed is not None:
            hits = [h for h in hits if h[0] in allowed]
        return hits[:k]
