# OmniSearch: multimodal AI search engine

Search text, PDFs, images and audio with natural language.
"Find the image showing a red car near a building" returns the matching picture, even when its file is named `IMG_0001.png`.
"Where does this document discuss database indexing?" returns the paragraph along with a page citation (`Data Systems Handbook, p. 3`).

```
             ┌──────────── ingest ────────────┐
 .txt .md ──►│ overlapping word windows       │──► BM25 (in-process / OpenSearch)
 .pdf     ──►│ per-page chunks → page no.     │──► MiniLM vectors (numpy+IVF / FAISS HNSW / pgvector HNSW)
 images   ──►│ CLIP image embedding + caption │──► CLIP vectors (separate space)
 audio    ──►│ Whisper → timestamped chunks   │──► metadata, logs (SQLite / PostgreSQL)
             └────────────────────────────────┘
 query ─► BM25 ─┐
        ─► dense (Rocchio-adjusted by your feedback) ─┼─► RRF fusion ─► personal boosts ─► cross-encoder rerank ─► results + citations
        ─► CLIP text tower vs images ─────────────────┘                                                         └─► query log → analytics
```

## What's inside

| Area | Implementation | File |
|---|---|---|
| Lexical search | Okapi BM25 with an inverted index (k1=1.2, b=0.75). Optional OpenSearch adapter | `backend/omnisearch/bm25.py` |
| Semantic search | `all-MiniLM-L6-v2` sentence embeddings, cosine similarity | `embeddings.py` |
| Image-text retrieval | OpenAI CLIP ViT-B/32: images are encoded by the vision tower and queries by the text tower. Also query-by-image | `embeddings.py`, `engine.py` |
| ANN | Exact numpy for small corpora. Above 20k vectors: FAISS HNSW, or a pure-numpy IVF index when FAISS can't load. pgvector HNSW in Docker | `vectors.py` |
| Hybrid search | Reciprocal Rank Fusion (k=60). Raw BM25 and cosine scores are never added together | `fusion.py` |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder, slot-preserving: images keep their fused positions and text results are reordered around them | `engine.py::_rerank` |
| PDF understanding | Per-page extraction. Chunks never cross a page, so every hit cites `p. N` and links to `file.pdf#page=N` | `ingest.py` |
| Audio | faster-whisper `tiny` transcription, grouped into ~30 s chunks with `@ mm:ss–mm:ss` citations. A `.transcript.json` sidecar can be used instead | `ingest.py` |
| Personalization | Rocchio query expansion from each user's 👍/👎 (q' = q + 0.6·mean(rel) − 0.25·mean(nonrel)), ×1.5 / ×0.3 boosts on rated items, and a soft modality preference from clicks | `engine.py` |
| Analytics | Query volume trend, zero-result queries, p50/p95/p99 latency (overall and per mode), CTR, mean click rank, feedback satisfaction | `analytics.py` |
| Evaluation | Precision@K, Recall@K, NDCG@K (exponential gain), MRR. PDFs are judged per page | `metrics.py`, `scripts/evaluate.py` |
| UI | React (Vite): search with filters and mode switches, signal badges per result, feedback buttons, library upload, analytics dashboard | `frontend/src` |

## Results on the sample corpus

There are 13 queries with graded judgements (`sample_data/queries.json`) over 16 files: 8 notes, a 4-page PDF, 5 images (three with opaque filenames) and 2 audio clips, one of which is real speech transcribed by Whisper. The models are the real pretrained ones (ONNX runtime, CPU).

| Configuration | P@1 | P@5 | R@5 | R@10 | NDCG@5 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| BM25 | 0.846 | 0.262 | 0.833 | 0.833 | 0.788 | 0.788 | 0.885 |
| Dense (MiniLM + CLIP) | 0.692 | 0.277 | 0.910 | 1.000 | 0.822 | 0.846 | 0.846 |
| Hybrid (RRF) | **0.923** | 0.308 | 0.974 | **1.000** | 0.928 | 0.930 | **0.962** |
| Hybrid + rerank | **0.923** | **0.323** | **1.000** | **1.000** | **0.937** | **0.937** | **0.962** |

BM25 misses vocabulary mismatches ("lookups in a big table faster" vs "index") and can't see image content. Dense search alone ranks some exact-term matches lower. Fusion gets the strengths of both. The corpus is small, so read this as a demonstration of the evaluation harness, not as a benchmark claim. Point `--corpus`/`--queries` at your own data for real numbers.

Measured with the rerank depth at its default of 20 and models warmed first. Mean latency per query on CPU: BM25 0.4 ms, dense 67 ms (MiniLM + CLIP query encoding), hybrid 49 ms, hybrid + rerank 351 ms. Reranking is the cost: disable it per query (`rerank: false`) when latency matters more than the last bit of precision.

Scalability (`scripts/benchmark.py --n 1000000 --skip-bm25`, 1M synthetic 384-d vectors, CPU, run on this dev laptop):

| N = 1,000,000 | p50 | p95 | recall@10 vs exact |
|---|---|---|---|
| exact (brute force) | 60.7 ms | 66.1 ms | 1.000 |
| IVF nprobe=4 | 5.8 ms | 10.6 ms | 0.967 |
| IVF nprobe=16 | 11.1 ms | 16.9 ms | 0.990 |
| IVF nprobe=64 | 49.8 ms | 77.3 ms | 0.996 |

The IVF index (1,000 k-means lists) built in 13.8 s. The vectors are drawn around 256 cluster centres with `NOISE = 2.5`. **ANN recall depends heavily on how clustered the data is**: with `NOISE = 4.0` (almost no structure), recall at the same nprobe values falls to 0.07–0.34. Tune `nprobe` (IVF) or `ef_search` (HNSW) against your own embeddings.

Lexical search at scale: the in-process Python BM25 takes ~50 ms p50 at 100k chunks and ~200 ms at 300k. At a million chunks its dict postings would need several GB, so it was not measured there. That is the job of OpenSearch in the Docker stack (`OMNI_OPENSEARCH_URL`), with vectors in pgvector HNSW (`OMNI_VECTOR_BACKEND=pgvector`).

## Run it on another Windows PC (quick start)

1. Copy the project folder **without** `.venv`, `frontend\node_modules` and `backend\data`. Those are specific to this machine and get recreated. Keep `frontend\dist` so the other PC doesn't need Node.js. Optionally include `backend\model_cache` (~750 MB) to skip the model download.
2. On the other PC, install [Python 3.11+](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"**.
3. Double-click `setup.bat`, or run it from cmd. It creates `.venv`, installs packages, downloads the models and indexes the sample data. It needs internet and takes about 5–10 minutes the first time.
4. Double-click `run.bat`. The browser opens at http://127.0.0.1:8000.

Models run on ONNX Runtime by default (`OMNI_RUNTIME=onnx`), so every PC behaves the same and PyTorch is not needed. To try PyTorch instead: `pip install -r backend\requirements-torch.txt` and set `OMNI_RUNTIME=torch`.

## Run it locally

Requires Python 3.11+ and Node 18+.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r backend\requirements.txt
cd frontend; npm install; npx vite build; cd ..
cd backend
..\.venv\Scripts\python scripts\make_sample_corpus.py
..\.venv\Scripts\python scripts\evaluate.py --reindex
..\.venv\Scripts\python -m uvicorn omnisearch.api:app --port 8000
```

Open http://localhost:8000. FastAPI serves the built UI. For UI development, run `npm run dev` in `frontend/` (it proxies `/api` and `/media` to port 8000).

To regenerate the spoken audio sample on Windows: `powershell backend\scripts\make_speech_sample.ps1`.

Model runtimes: each model tries **ONNX Runtime (fastembed) → a deterministic fallback**, with PyTorch tried first only when `OMNI_RUNTIME=torch`, and the active runtime is shown in `/api/stats` and on the evaluation report. The ONNX path uses the same pretrained weights without needing torch. That matters on Windows machines where Smart App Control / Application Control blocks torch's DLLs. The first run downloads about 750 MB of weights (MiniLM, CLIP ViT-B/32, the cross-encoder and Whisper tiny) into `backend/model_cache/`. Set `OMNI_MODELS=fallback` to run without any downloads, which is how the test suite runs.

Tests: `cd backend; ..\.venv\Scripts\python -m pytest -q`

## Full stack with Docker

```powershell
docker compose up --build
```

This starts PostgreSQL + pgvector (metadata, query logs and HNSW vector tables), OpenSearch (BM25) and the API + UI on :8000. Index the sample data inside the container:

```powershell
docker compose exec api python scripts/evaluate.py --reindex --corpus /app/sample_data/corpus --queries /app/sample_data/queries.json
```

## Configuration (`OMNI_*` environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `OMNI_DATA_DIR` | `backend/data` | SQLite DB, vector files, uploaded media |
| `OMNI_MODELS` | `auto` | `auto` / `real` (fail if models missing) / `fallback` |
| `OMNI_DATABASE_URL` | – | `postgresql://…`: use PostgreSQL for metadata and logs |
| `OMNI_VECTOR_BACKEND` | `local` | `pgvector` to store vectors in PostgreSQL |
| `OMNI_OPENSEARCH_URL` | – | e.g. `http://localhost:9200`: BM25 served by OpenSearch |
| `OMNI_CHUNK_WORDS` / `OMNI_CHUNK_OVERLAP` | 120 / 30 | Chunk window and overlap |
| `OMNI_CANDIDATES` / `OMNI_RERANK_TOP` / `OMNI_RRF_K` | 50 / 20 / 60 | Retrieval depth, rerank depth, RRF constant |

## API

| Method | Path | |
|---|---|---|
| POST | `/api/search` | `{query, k, modalities[], mode: hybrid\|bm25\|dense, rerank, user_id, personalize}` |
| POST | `/api/search/by-image` | multipart `file`: visually similar images |
| GET/POST/DELETE | `/api/documents` | list / upload (multipart `files`) / delete |
| POST | `/api/feedback` | `{user_id, chunk_id, label: 1\|0\|-1, query_id}` |
| POST | `/api/click` | `{chunk_id, rank, query_id, user_id}` |
| GET | `/api/analytics?days=7` | trends, zero-result queries, latency, CTR |
| GET | `/api/evaluation` | latest offline evaluation report |
| GET | `/api/stats` | index sizes, models and runtimes |

Interactive docs: http://localhost:8000/docs
