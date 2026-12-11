"""Scalability benchmark for the retrieval layer on synthetic data.

  python scripts/benchmark.py --n 100000 --dim 384 --queries 200

Measures index build time, query latency (p50/p95) and ANN recall@10 against exact search,
for BM25, exact dense search and FAISS HNSW. Synthetic vectors are drawn around a set of
cluster centres so the neighbour structure is not trivially uniform.

Scaling to millions of chunks: run with --n 1000000 (needs ~1.5 GB RAM for 384-d float32),
or point OMNI_VECTOR_BACKEND=pgvector / OMNI_OPENSEARCH_URL at the Docker stack, where the
HNSW index lives in PostgreSQL and BM25 in OpenSearch shards.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omnisearch.bm25 import BM25Index  # noqa: E402
from omnisearch.embeddings import l2_normalize  # noqa: E402
from omnisearch.vectors import LocalVectorIndex  # noqa: E402

VOCAB_SIZE = 20_000
NOISE = 2.5  # cluster spread: higher = harder neighbour structure, ANN recall < 1


def synth_text(rng: random.Random, vocab: list[str], words: int = 60) -> str:
    # Zipf-like term distribution, as in natural language.
    # Zipf-ish ranks: P(rank r) ~ 1/r over the whole vocabulary.
    return " ".join(vocab[min(int(len(vocab) ** rng.random()) - 1, len(vocab) - 1)] for _ in range(words))


def pct(xs, p):
    return float(np.percentile(xs, p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--skip-bm25", action="store_true")
    args = ap.parse_args()

    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    ids = [f"c{i}" for i in range(args.n)]
    print(f"N={args.n:,} chunks, dim={args.dim}, {args.queries} queries\n")

    # ---- dense -------------------------------------------------------------
    centres = nrng.standard_normal((256, args.dim), dtype=np.float32)

    def draw(n: int) -> np.ndarray:
        # float32 throughout, in blocks: 1M x 384 is 1.5 GB, so avoid float64 temporaries.
        out = np.empty((n, args.dim), dtype=np.float32)
        for i in range(0, n, 100_000):
            m = min(100_000, n - i)
            block = nrng.standard_normal((m, args.dim), dtype=np.float32)
            block *= NOISE
            block += centres[nrng.integers(0, 256, m)]
            block /= np.linalg.norm(block, axis=1, keepdims=True)
            out[i : i + m] = block
        return out

    vecs = draw(args.n)
    queries = draw(args.queries)

    # Both indexes share one matrix (no copies): set the fields directly instead of add().
    exact = LocalVectorIndex(args.dim, ann_threshold=10**12)
    exact.ids, exact.pos, exact.mat = ids, {d: i for i, d in enumerate(ids)}, vecs
    t = time.perf_counter()
    truth, lat = [], []
    for q in queries:
        t1 = time.perf_counter()
        truth.append({d for d, _ in exact.search(q, 10)})
        lat.append((time.perf_counter() - t1) * 1000)
    print(f"exact dense   : p50 {pct(lat, 50):7.2f} ms  p95 {pct(lat, 95):7.2f} ms  (brute force, recall 1.000)")

    ann = LocalVectorIndex(args.dim, ann_threshold=0)
    ann.ids, ann.pos, ann.mat = exact.ids, exact.pos, vecs
    t = time.perf_counter()
    ann._ensure_ann()
    build = time.perf_counter() - t
    kind = type(ann._ann).__name__
    knob = "efSearch" if hasattr(ann._ann, "hnsw") else "nprobe"
    print(f"ANN index     : {kind}, built in {build:.1f}s")
    for val in (32, 64, 128, 256) if knob == "efSearch" else (4, 8, 16, 32, 64):
        if knob == "efSearch":
            ann._ann.hnsw.efSearch = val
        else:
            ann._ann.nprobe = val
        if True:
            lat, rec = [], []
            for q, tr in zip(queries, truth):
                t1 = time.perf_counter()
                got = {d for d, _ in ann.search(q, 10)}
                lat.append((time.perf_counter() - t1) * 1000)
                rec.append(len(got & tr) / 10)
            print(f"{knob}={val:<5}: p50 {pct(lat, 50):7.2f} ms  p95 {pct(lat, 95):7.2f} ms  recall@10 {np.mean(rec):.3f}")

    # ---- lexical -----------------------------------------------------------
    if not args.skip_bm25:
        # Python dict postings: fine to ~100k chunks, several GB at 1M. Use OpenSearch at that scale.
        vocab = [f"w{i}" for i in range(VOCAB_SIZE)]
        bm = BM25Index()
        t = time.perf_counter()
        bm.add((i, synth_text(rng, vocab)) for i in ids)
        build = time.perf_counter() - t
        lat = []
        for _ in range(args.queries):
            q = synth_text(rng, vocab, 3)  # query terms follow the same Zipf distribution
            t1 = time.perf_counter()
            bm.search(q, 10)
            lat.append((time.perf_counter() - t1) * 1000)
        print(f"BM25 (python) : p50 {pct(lat, 50):7.2f} ms  p95 {pct(lat, 95):7.2f} ms  (build {build:.1f}s,"
              f" {len(bm.postings):,} terms)")


if __name__ == "__main__":
    main()
