import math

import numpy as np
import pytest

from omnisearch.bm25 import BM25Index
from omnisearch.embeddings import HashingTextEmbedder, LexicalOverlapReranker
from omnisearch.fusion import rrf
from omnisearch.metrics import evaluate, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from omnisearch.text import chunk_words, tokenize
from omnisearch.vectors import LocalVectorIndex


def test_tokenize_drops_stopwords():
    assert tokenize("Where is THE B-tree index?") == ["b", "tree", "index"]


def test_chunking_overlap_and_coverage():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_words(" ".join(words), size=100, overlap=20)
    assert [(c.start_word, c.end_word) for c in chunks] == [(0, 100), (80, 180), (160, 250)]
    assert chunks[1].text.split()[:20] == chunks[0].text.split()[-20:]
    assert chunk_words("", 10, 2) == []
    with pytest.raises(ValueError):
        chunk_words("a b", 10, 10)


def test_bm25_ranks_and_matches_formula():
    idx = BM25Index(k1=1.2, b=0.75)
    idx.add([("a", "database index btree"), ("b", "bread baking oven"), ("c", "index of a book")])
    hits = idx.search("database index", 10)
    assert hits[0][0] == "a" and {h[0] for h in hits} == {"a", "c"}
    # hand-computed score for doc "a" (len 3, avgdl = 8/3)
    n, avgdl = 3, 8 / 3
    def term(df, tf=1, dl=3):
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        return idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert hits[0][1] == pytest.approx(term(1) + term(2))
    idx.remove(["a"])
    assert [h[0] for h in idx.search("database index", 10)] == ["c"]
    assert idx.search("index", 10, allowed={"b"}) == []


def test_rrf_fuses_by_rank():
    fused = rrf({"bm25": ["x", "y", "z"], "dense": ["y", "w"]}, k=60)
    assert fused[0][0] == "y"  # present in both lists
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0][2] == {"bm25": 2, "dense": 1}
    assert [d for d, _, _ in fused] == ["y", "x", "w", "z"]


def test_metrics_hand_computed():
    rel = {"a": 3, "b": 2, "c": 0, "d": 1}
    ranked = ["c", "a", "x", "d"]
    assert precision_at_k(ranked, rel, 2) == 0.5
    assert recall_at_k(ranked, rel, 4) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, rel) == 0.5
    dcg = 7 / math.log2(3) + 1 / math.log2(5)
    idcg = 7 + 3 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, rel, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b", "d"], rel, 3) == pytest.approx(1.0)
    m = evaluate({"q": ranked}, {"q": rel}, ks=(1,))
    assert m["P@1"] == 0 and m["MRR"] == 0.5


def test_vector_index_exact_and_hnsw_agree():
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(500, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"v{i}" for i in range(500)]
    exact = LocalVectorIndex(32, ann_threshold=10**9)
    ann = LocalVectorIndex(32, ann_threshold=0)
    exact.add(ids, vecs)
    ann.add(ids, vecs)
    q = vecs[7]
    assert ann._ensure_ann() is not None  # an ANN structure (HNSW or IVF) was really built
    assert exact._ensure_ann() is None
    assert exact.search(q, 1)[0][0] == "v7"
    e = {d for d, _ in exact.search(q, 10)}
    a = {d for d, _ in ann.search(q, 10)}
    assert len(e & a) >= 8
    assert {d for d, _ in exact.search(q, 5, allowed={"v1", "v2"})} == {"v1", "v2"}
    exact.remove(["v7"])
    assert exact.search(q, 1)[0][0] != "v7"


def test_numpy_ivf_recall():
    from omnisearch.vectors import NumpyIVF

    rng = np.random.default_rng(2)
    centres = rng.normal(size=(20, 32))
    vecs = (centres[rng.integers(0, 20, 3000)] + 0.5 * rng.normal(size=(3000, 32))).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ivf = NumpyIVF(vecs, nprobe=8)
    assert sum(len(l) for l in ivf.lists) == 3000
    rec = []
    for qi in range(0, 3000, 150):
        truth = set(np.argsort(-(vecs @ vecs[qi]))[:10])
        _, got = ivf.search(vecs[qi][None, :], 10)
        rec.append(len(truth & set(got[0])) / 10)
    assert np.mean(rec) >= 0.85


def test_vector_index_persists(tmp_path):
    p = tmp_path / "v.npz"
    idx = LocalVectorIndex(4, p)
    idx.add(["a", "b"], np.eye(4, dtype=np.float32)[:2])
    idx.save()
    again = LocalVectorIndex(4, p)
    assert again.search(np.array([0, 1, 0, 0]), 1)[0][0] == "b"


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingTextEmbedder(64)
    a, b = e.encode(["database indexing", "database indexes"]), e.encode(["database indexing"])
    assert np.allclose(a[0], b[0])
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-5)
    assert float(a[0] @ a[1]) > float(a[0] @ e.encode(["sourdough bread"])[0])


def test_fallback_reranker_prefers_coverage():
    s = LexicalOverlapReranker().score("btree index", ["the btree index is fast", "an index", "bread"])
    assert s[0] > s[1] > s[2]
