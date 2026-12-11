"""Rank fusion.

BM25 scores are unbounded and corpus-dependent, while cosine similarities sit in [-1, 1],
so adding them raw lets one retriever drown the other. Reciprocal Rank Fusion only uses
ranks:  RRF(d) = sum_r w_r / (k + rank_r(d)),  with k = 60 as in Cormack et al. (2009).
"""
from __future__ import annotations

from collections import defaultdict


def rrf(ranked_lists: dict[str, list[str]], k: int = 60,
        weights: dict[str, float] | None = None) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse named ranked lists. Returns (id, score, {list_name: 1-based rank}) sorted by score."""
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for name, ids in ranked_lists.items():
        w = (weights or {}).get(name, 1.0)
        for r, doc in enumerate(ids, start=1):
            if name in ranks[doc]:
                continue  # ignore duplicates within one list
            scores[doc] += w / (k + r)
            ranks[doc][name] = r
    return sorted(((d, s, ranks[d]) for d, s in scores.items()), key=lambda x: (-x[1], x[0]))


def min_max(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]
