"""HTTP API (FastAPI). Run:  uvicorn omnisearch.api:app --reload  (from backend/)."""
from __future__ import annotations

import json
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import analytics
from .config import Settings
from .engine import SearchEngine
from .ingest import IngestError, modality_of

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

engine: SearchEngine | None = None
settings = Settings()
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = SearchEngine(settings)
    # Load the reranker now and run it once, so the first user query does not pay for model loading.
    engine.models.reranker.score("warm up", ["warm up"])
    yield


app = FastAPI(title="OmniSearch", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
settings.ensure_dirs()
app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")


def eng() -> SearchEngine:
    if engine is None:
        raise HTTPException(503, "engine not ready")
    return engine


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(10, ge=1, le=100)
    modalities: list[Literal["text", "pdf", "image", "audio"]] = []
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    rerank: bool = True
    user_id: str | None = None
    personalize: bool = True


class FeedbackRequest(BaseModel):
    user_id: str = Field(min_length=1)
    chunk_id: str
    label: Literal[-1, 0, 1]
    query_id: str | None = None


class ClickRequest(BaseModel):
    chunk_id: str
    rank: int | None = None
    query_id: str | None = None
    user_id: str | None = None


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/stats")
def stats():
    return eng().stats()


@app.post("/api/search")
def search(req: SearchRequest):
    return eng().search(req.query, k=req.k, modalities=req.modalities, mode=req.mode, rerank=req.rerank,
                        user_id=req.user_id, personalize=req.personalize)


@app.post("/api/search/by-image")
async def search_by_image(file: UploadFile = File(...), k: int = 10):
    suffix = Path(file.filename or "q.png").suffix or ".png"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"query{suffix}"
        p.write_bytes(await file.read())
        try:
            return eng().search_by_image(p, k)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e


@app.get("/api/documents")
def list_documents():
    return eng().store.list_documents()


@app.post("/api/documents")
async def upload(files: list[UploadFile] = File(...)):
    ok, failed = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            name = Path(f.filename or "upload").name
            try:
                modality_of(Path(name))
            except IngestError as e:
                failed.append({"file": name, "error": str(e)})
                continue
            p = Path(tmp) / name
            p.write_bytes(await f.read())
            try:
                ok.append(eng().ingest_path(p, original_name=f"upload://{name}"))
            except IngestError as e:
                failed.append({"file": name, "error": str(e)})
    return {"ingested": ok, "failed": failed}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not eng().delete_document(doc_id):
        raise HTTPException(404, "no such document")
    return {"deleted": doc_id}


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    try:
        eng().feedback(req.user_id, req.chunk_id, req.label, req.query_id)
    except KeyError:
        raise HTTPException(404, "no such chunk") from None
    return {"ok": True}


@app.post("/api/click")
def click(req: ClickRequest):
    eng().click(req.user_id, req.chunk_id, req.rank, req.query_id)
    return {"ok": True}


@app.get("/api/analytics")
def get_analytics(days: int = 7):
    return analytics.summary(eng().store, days)


@app.get("/api/evaluation")
def evaluation():
    """Latest offline evaluation report written by scripts/evaluate.py."""
    p = settings.data_dir / "eval_report.json"
    if not p.exists():
        return {"available": False}
    return {"available": True} | json.loads(p.read_text(encoding="utf-8"))


# Serve the built React app (frontend/dist) when present, so one process hosts everything.
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = FRONTEND_DIST / path
        return FileResponse(f if path and f.is_file() else FRONTEND_DIST / "index.html")
