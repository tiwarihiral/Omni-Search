"""End-to-end over the generated sample corpus, with deterministic fallback models."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_sample_corpus  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("omni")
    corpus = root / "sample" / "corpus"
    make_sample_corpus.main(corpus)
    mp = pytest.MonkeyPatch()
    mp.setenv("OMNI_DATA_DIR", str(root / "data"))
    mp.setenv("OMNI_MODELS", "fallback")
    from omnisearch.config import Settings
    from omnisearch.engine import SearchEngine

    engine = SearchEngine(Settings())
    done, failed = engine.ingest_dir(corpus)
    yield engine, done, failed, root
    mp.undo()


def test_ingests_every_modality(env):
    engine, done, failed, _ = env
    assert failed == []
    assert {d["modality"] for d in done} == {"text", "pdf", "image", "audio"}
    # sidecar caption / transcript files are not ingested as documents of their own
    assert not any(d["title"].endswith("transcript") for d in done)
    assert len(done) == 8 + 1 + 5 + 1 + (1 if (env[3] / "sample" / "corpus" / "vector_db_lecture.wav").exists() else 0)


def test_pdf_page_citation(env):
    engine = env[0]
    res = engine.search("B+ tree LSM inverted index", k=5, modalities=["pdf"])
    top = res["results"][0]
    assert top["modality"] == "pdf" and top["page"] == 3
    assert top["citation"].endswith("p. 3") and top["media_url"].endswith("#page=3")


def test_audio_timestamp_citation(env):
    res = env[0].search("reciprocal rank fusion hybrid", k=3, modalities=["audio"])
    top = res["results"][0]
    assert top["modality"] == "audio" and top["start_sec"] is not None and "@" in top["citation"]


def test_hybrid_fuses_signals_and_logs(env):
    engine = env[0]
    res = engine.search("database indexing", k=5, user_id="u1")
    assert res["query_id"] and res["results"]
    assert any(len(r["signals"]) >= 2 for r in res["results"])
    assert res["results"][0]["title"].lower().startswith(("database", "data systems", "making"))
    assert engine.store.query_rows(0)[-1][3] == "database indexing"


def test_zero_result_query_is_recorded(env):
    engine = env[0]
    res = engine.search("qwxzzt", k=5)
    assert res["results"] == []
    from omnisearch import analytics

    s = analytics.summary(engine.store)
    assert any(z["query"] == "qwxzzt" for z in s["zero_result_queries"])
    assert s["zero_result_rate"] > 0


def test_feedback_personalises_ranking(env):
    engine = env[0]
    base = engine.search("index", k=10, user_id="u2", rerank=False)
    ids = [r["chunk_id"] for r in base["results"]]
    target = ids[-1]
    engine.feedback("u2", target, 1, base["query_id"])
    after = engine.search("index", k=10, user_id="u2", rerank=False)
    new_ids = [r["chunk_id"] for r in after["results"]]
    assert target in new_ids and new_ids.index(target) < ids.index(target)
    # other users are unaffected
    other = engine.search("index", k=10, user_id="u3", rerank=False)
    assert [r["chunk_id"] for r in other["results"]] == ids


def test_evaluation_runs(env):
    engine, _, _, root = env
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate

    queries = json.loads((root / "sample" / "queries.json").read_text())
    report = evaluate.run(engine, queries)
    assert set(report["configs"]) == {"bm25", "dense", "hybrid", "hybrid+rerank"}
    for m in report["configs"].values():
        assert 0 <= m["NDCG@10"] <= 1
    assert report["configs"]["hybrid"]["R@10"] >= report["configs"]["bm25"]["R@10"] - 1e-9


def test_api_roundtrip(env, monkeypatch):
    engine, *_ = env
    from omnisearch import api

    with TestClient(api.app) as client:
        api.engine = engine  # reuse the indexed engine
        r = client.post("/api/search", json={"query": "write-ahead log", "k": 3, "user_id": "api"})
        assert r.status_code == 200
        hit = r.json()["results"][0]
        assert client.post("/api/feedback", json={"user_id": "api", "chunk_id": hit["chunk_id"], "label": 1}).json()["ok"]
        assert client.post("/api/click", json={"chunk_id": hit["chunk_id"], "rank": 1}).json()["ok"]
        assert client.get("/api/analytics").json()["total_queries"] >= 1
        up = client.post("/api/documents", files=[("files", ("note.txt", b"zebra crossings and traffic lights", "text/plain"))])
        doc = up.json()["ingested"][0]
        assert client.post("/api/search", json={"query": "zebra"}).json()["results"][0]["doc_id"] == doc["id"]
        assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
        assert client.post("/api/search", json={"query": "zebra"}).json()["results"] == []
        bad = client.post("/api/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
        assert bad.json()["failed"]
