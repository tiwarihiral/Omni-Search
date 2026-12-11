"""Runtime configuration, read from environment variables (prefix OMNI_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"OMNI_{name}", default)


@dataclass
class Settings:
    # Where local state lives (SQLite DB, vector files, uploaded media).
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(BACKEND_DIR / "data"))).resolve())

    # "auto": use pretrained models if they load, else deterministic fallbacks.
    # "real": require pretrained models.  "fallback": never load models (fast tests).
    models: str = field(default_factory=lambda: _env("MODELS", "auto"))
    # "onnx" (default): pretrained models on ONNX Runtime - same weights, no PyTorch, same on every PC.
    # "torch": try PyTorch first (needs requirements-torch.txt), then ONNX.
    runtime: str = field(default_factory=lambda: _env("RUNTIME", "onnx"))
    text_model: str = field(default_factory=lambda: _env("TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    clip_model: str = field(default_factory=lambda: _env("CLIP_MODEL", "ViT-B-32"))
    clip_pretrained: str = field(default_factory=lambda: _env("CLIP_PRETRAINED", "openai"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "tiny"))

    # Storage backends. Empty = local in-process implementations.
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))  # postgresql://...
    opensearch_url: str = field(default_factory=lambda: _env("OPENSEARCH_URL", ""))  # http://localhost:9200
    vector_backend: str = field(default_factory=lambda: _env("VECTOR_BACKEND", "local"))  # local | pgvector

    # Chunking
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "120")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "30")))

    # Retrieval
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "50")))
    rerank_top: int = field(default_factory=lambda: int(_env("RERANK_TOP", "20")))
    rrf_k: int = field(default_factory=lambda: int(_env("RRF_K", "60")))

    # Downloaded model weights (kept outside data_dir so wiping the index keeps the ~600 MB cache).
    model_cache: Path = field(default_factory=lambda: Path(_env("MODEL_CACHE", str(BACKEND_DIR / "model_cache"))).resolve())

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "omnisearch.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
