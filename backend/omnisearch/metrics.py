"""Offline retrieval metrics.

qrels: {query_id: {doc_id: graded relevance (0 = not relevant, 1, 2, 3 ...)}}
run:   {query_id: [doc_id ranked best first]}
"""
from __future__ import annotations

import math
from statistics import mean


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / k


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    n_rel = sum(1 for g in relevant.values() if g > 0)
    if n_rel == 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / n_rel


def dcg_at_k(gains: list[float], k: int) -> float:
    # Exponential gain (2^rel - 1) rewards highly relevant hits more than linear gain.
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    ideal = dcg_at_k(sorted(relevant.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k([relevant.get(d, 0) for d in ranked], k) / ideal


def reciprocal_rank(ranked: list[str], relevant: dict[str, int]) -> float:
    for i, d in enumerate(ranked, start=1):
        if relevant.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def evaluate(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], ks=(1, 3, 5, 10)) -> dict[str, float]:
    """Mean of each metric over the queries in qrels (a query missing from run scores 0)."""
    out: dict[str, float] = {}
    qids = list(qrels)
    for k in ks:
        out[f"P@{k}"] = mean(precision_at_k(run.get(q, []), qrels[q], k) for q in qids)
        out[f"R@{k}"] = mean(recall_at_k(run.get(q, []), qrels[q], k) for q in qids)
        out[f"NDCG@{k}"] = mean(ndcg_at_k(run.get(q, []), qrels[q], k) for q in qids)
    out["MRR"] = mean(reciprocal_rank(run.get(q, []), qrels[q]) for q in qids)
    return out
