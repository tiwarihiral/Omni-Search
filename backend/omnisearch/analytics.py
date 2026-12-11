"""Search analytics computed from the query, click and feedback logs."""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from .store import Store


def _pct(values: list[float], p: float) -> float:
    return round(float(np.percentile(values, p)), 2) if values else 0.0


def summary(store: Store, days: int = 7) -> dict:
    since = time.time() - days * 86400
    queries = store.query_rows(since)
    clicks = store.click_rows(since)
    feedback = store.feedback_rows(since)

    lat = [q[7] for q in queries]
    zero = [q for q in queries if q[6] == 0]
    norm = Counter(q[3].lower().strip() for q in queries)
    zero_norm = Counter(q[3].lower().strip() for q in zero)

    per_day: dict[str, dict] = defaultdict(lambda: {"queries": 0, "zero": 0, "lat": []})
    for q in queries:
        day = datetime.fromtimestamp(q[1], tz=timezone.utc).strftime("%Y-%m-%d")
        per_day[day]["queries"] += 1
        per_day[day]["zero"] += q[6] == 0
        per_day[day]["lat"].append(q[7])

    clicked_q = {c[0] for c in clicks if c[0]}
    ranks = [c[2] for c in clicks if c[2] is not None]
    by_mode: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        by_mode[q[5] or "hybrid"].append(q[7])

    pos = sum(1 for f in feedback if f[2] > 0)
    neg = sum(1 for f in feedback if f[2] < 0)
    n = len(queries)
    return {
        "window_days": days,
        "total_queries": n,
        "unique_queries": len(norm),
        "unique_users": len({q[2] for q in queries if q[2]}),
        "zero_result_rate": round(len(zero) / n, 4) if n else 0.0,
        "latency_ms": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
                       "mean": round(float(np.mean(lat)), 2) if lat else 0.0},
        "latency_by_mode": {m: {"p50": _pct(v, 50), "p95": _pct(v, 95), "count": len(v)} for m, v in by_mode.items()},
        # Relevance proxies from implicit (clicks) and explicit (thumbs) feedback.
        "click_through_rate": round(len(clicked_q) / n, 4) if n else 0.0,
        "mean_click_rank": round(float(np.mean(ranks)), 2) if ranks else None,
        "mean_reciprocal_click_rank": round(float(np.mean([1 / r for r in ranks if r > 0])), 4) if ranks else None,
        "feedback": {"positive": pos, "negative": neg,
                     "satisfaction": round(pos / (pos + neg), 4) if pos + neg else None},
        "top_queries": [{"query": q, "count": c} for q, c in norm.most_common(10)],
        "zero_result_queries": [{"query": q, "count": c} for q, c in zero_norm.most_common(20)],
        "trend": [{"day": d, "queries": v["queries"], "zero_results": v["zero"], "p50_ms": _pct(v["lat"], 50)}
                  for d, v in sorted(per_day.items())],
        "recent": [{"query": q[3], "results": q[6], "latency_ms": round(q[7], 1), "mode": q[5],
                    "ts": q[1]} for q in reversed(queries[-15:])],
    }
