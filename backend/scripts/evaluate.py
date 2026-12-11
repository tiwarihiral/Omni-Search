"""Offline retrieval evaluation: Precision@K, Recall@K, NDCG@K, MRR per retrieval configuration.

  python scripts/evaluate.py [--queries ../sample_data/queries.json] [--corpus ../sample_data/corpus] [--reindex]

Results are judged at document level, except PDFs which are judged per page ("file.pdf#3"),
so page-level citations are part of what is measured. The report is saved to
<data_dir>/eval_report.json, where the API's /api/evaluation endpoint serves it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omnisearch.config import Settings  # noqa: E402
from omnisearch.engine import SearchEngine  # noqa: E402
from omnisearch.metrics import evaluate  # noqa: E402

CONFIGS = {
    "bm25": dict(mode="bm25", rerank=False),
    "dense": dict(mode="dense", rerank=False),
    "hybrid": dict(mode="hybrid", rerank=False),
    "hybrid+rerank": dict(mode="hybrid", rerank=True),
}


def judged_ids(results: list[dict], doc_names: dict[str, str]) -> list[str]:
    out: list[str] = []
    for r in results:
        name = doc_names.get(r["doc_id"], r["doc_id"])
        key = f"{name}#{r['page']}" if r["page"] is not None else name
        if key not in out:
            out.append(key)
    return out


def run(engine: SearchEngine, queries: list[dict], k: int = 10) -> dict:
    doc_names = {d["id"]: Path(d["source_path"] or "").name for d in engine.store.list_documents()}
    qrels = {q["id"]: q["qrels"] for q in queries}
    # Warm every model once so per-config latency excludes model loading / first-call costs.
    engine.search("warm up", k=1, rerank=True, log_query=False, personalize=False)
    report: dict = {"generated_at": time.time(), "models": engine.models.describe(), "configs": {}, "per_query": {},
                    "settings": {"candidates": engine.s.candidates, "rerank_top": engine.s.rerank_top,
                                 "rrf_k": engine.s.rrf_k}}
    for name, cfg in CONFIGS.items():
        runs, lat = {}, []
        for q in queries:
            res = engine.search(q["query"], k=k, log_query=False, personalize=False, **cfg)
            runs[q["id"]] = judged_ids(res["results"], doc_names)
            lat.append(res["timings_ms"]["total"])
            report["per_query"].setdefault(q["id"], {"query": q["query"]})[name] = runs[q["id"]][:5]
        metrics = evaluate(runs, qrels, ks=(1, 3, 5, 10))
        metrics["mean_latency_ms"] = round(sum(lat) / len(lat), 2)
        report["configs"][name] = {m: round(v, 4) for m, v in metrics.items()}
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=root / "sample_data" / "queries.json")
    ap.add_argument("--corpus", type=Path, default=root / "sample_data" / "corpus")
    ap.add_argument("--reindex", action="store_true", help="ingest the corpus first")
    args = ap.parse_args()

    engine = SearchEngine(Settings())
    if args.reindex or engine.store.counts()["documents"] == 0:
        done, failed = engine.ingest_dir(args.corpus)
        print(f"ingested {len(done)} files" + (f", {len(failed)} failed: {failed}" if failed else ""))
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    report = run(engine, queries)
    out = engine.s.data_dir / "eval_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    cols = ["P@1", "P@5", "R@5", "R@10", "NDCG@5", "NDCG@10", "MRR", "mean_latency_ms"]
    print(f"\nmodels: {report['models']}\n")
    print(f"{'config':<15}" + "".join(f"{c.replace('mean_latency_ms', 'latency_ms'):>12}" for c in cols))
    for name, m in report["configs"].items():
        print(f"{name:<15}" + "".join(f"{m[c]:>12.3f}" for c in cols))
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()
