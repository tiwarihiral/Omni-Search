"""Embedding models.

Two separate vector spaces are used on purpose:
  * a sentence-embedding model (MiniLM) for text, PDF and audio-transcript chunks;
  * CLIP for images, queried with CLIP's *text* tower so "a red car near a building"
    lands next to matching photos.
CLIP truncates at 77 tokens, so it is a poor fit for paragraphs; MiniLM cannot see images.

Every model has a deterministic fallback so the system (and the tests) run without
downloading weights.
"""
from __future__ import annotations

import hashlib
import logging
from functools import cached_property
from pathlib import Path

import numpy as np

from .text import tokenize

log = logging.getLogger(__name__)


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class HashingTextEmbedder:
    """Feature-hashing embedder over word unigrams and character trigrams.

    No semantics, but deterministic, dependency-free and good at near-duplicate and
    morphological matches, which is enough to exercise the dense pipeline in tests.
    """

    name = "hashing-fallback"
    min_score = 0.12  # below this cosine a "dense hit" is noise, so it is dropped

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = tokenize(text)
        feats = list(words)
        for w in words:
            padded = f"#{w}#"
            feats.extend(padded[i : i + 3] for i in range(len(padded) - 2))
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return l2_normalize(out)


class SentenceTransformerEmbedder:
    min_score = 0.25

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


class ClipEmbedder:
    """open_clip wrapper: images and short texts into one shared space."""

    # CLIP text-image cosines are compressed (~0.15 unrelated, ~0.30 strong match).
    min_score = 0.22

    def __init__(self, model_name: str, pretrained: str):
        import open_clip
        import torch

        self._torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"{model_name}/{pretrained}"
        self.dim = int(self.model.text_projection.shape[1]) if hasattr(self.model, "text_projection") else 512

    def encode_text(self, texts: list[str]) -> np.ndarray:
        with self._torch.no_grad():
            feats = self.model.encode_text(self.tokenizer(texts))
        return l2_normalize(feats.cpu().numpy())

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        from PIL import Image

        batch = self._torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths])
        with self._torch.no_grad():
            feats = self.model.encode_image(batch)
        return l2_normalize(feats.cpu().numpy())


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")
        self.name = model_name

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self.model.predict([(query, p) for p in passages], batch_size=32), dtype=np.float32)


class LexicalOverlapReranker:
    """Fallback reranker: fraction of query terms present, weighted by proximity of first hits."""

    name = "lexical-overlap-fallback"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        q = set(tokenize(query))
        if not q:
            return np.zeros(len(passages), dtype=np.float32)
        out = []
        for p in passages:
            toks = tokenize(p)
            pos = {t: i for i, t in reversed(list(enumerate(toks)))}
            hits = [pos[t] for t in q if t in pos]
            coverage = len(hits) / len(q)
            span = (max(hits) - min(hits) + 1) if len(hits) > 1 else 1
            out.append(coverage + 0.1 * len(hits) / span)
        return np.asarray(out, dtype=np.float32)


class Transcriber:
    """faster-whisper speech-to-text, returning timestamped segments."""

    def __init__(self, model_size: str):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    @staticmethod
    def load_audio(path: Path, rate: int = 16000) -> np.ndarray:
        """Decode any audio file to mono float32 at 16 kHz (what Whisper expects).

        Done here rather than by faster-whisper, whose decoder passes options newer PyAV rejects.
        """
        import av

        chunks = []
        with av.open(str(path)) as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        return pcm.astype(np.float32) / 32768.0

    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        segments, _ = self.model.transcribe(self.load_audio(path), vad_filter=True)
        return [(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]


# ---------------------------------------------------------------- ONNX runtime
# The same pretrained weights exported to ONNX and served by fastembed/onnxruntime.
# Used when PyTorch is unavailable (e.g. its DLLs are blocked by OS policy) - no torch needed.


class OnnxTextEmbedder:
    min_score = 0.25

    def __init__(self, model_name: str, cache_dir: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name, cache_dir=cache_dir)
        self.name = f"{model_name} (onnx)"
        self.dim = int(next(iter(self.model.embed(["probe"]))).shape[0])

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack(list(self.model.embed(texts, batch_size=64))))


class OnnxClipEmbedder:
    """OpenAI CLIP ViT-B/32, text and vision towers exported separately (same joint space)."""

    min_score = 0.22

    def __init__(self, cache_dir: str, text_model: str = "Qdrant/clip-ViT-B-32-text",
                 vision_model: str = "Qdrant/clip-ViT-B-32-vision"):
        from fastembed import ImageEmbedding, TextEmbedding

        self.text_model = TextEmbedding(text_model, cache_dir=cache_dir)
        self.vision_model = ImageEmbedding(vision_model, cache_dir=cache_dir)
        self.name = "ViT-B-32/openai (onnx)"
        self.dim = int(next(iter(self.text_model.embed(["probe"]))).shape[0])

    def encode_text(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.stack(list(self.text_model.embed(texts))))

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        return l2_normalize(np.stack(list(self.vision_model.embed([str(p) for p in paths]))))


class OnnxCrossEncoder:
    def __init__(self, model_name: str, cache_dir: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name, cache_dir=cache_dir)
        self.name = f"{model_name} (onnx)"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(list(self.model.rerank(query, passages)), dtype=np.float32)


_TORCH_OK: bool | None = None


def torch_available() -> bool:
    """Import torch once; a failure (missing, or DLLs blocked) is cached, not retried per model."""
    global _TORCH_OK
    if _TORCH_OK is None:
        try:
            import torch  # noqa: F401

            _TORCH_OK = True
        except Exception as e:  # noqa: BLE001 - ImportError or OSError from blocked DLLs
            log.warning("PyTorch unavailable (%s); trying the ONNX runtime", str(e).splitlines()[0])
            _TORCH_OK = False
    return _TORCH_OK


class Models:
    """Lazily loads each model, trying runtimes in order: torch -> onnx -> deterministic fallback.

    settings.models: "auto" (degrade silently), "real" (fail rather than use a fallback),
    "fallback" (never load pretrained weights).
    """

    def __init__(self, settings):
        self.s = settings
        self.runtimes: dict[str, str] = {}

    @property
    def cache_dir(self) -> str:
        self.s.model_cache.mkdir(parents=True, exist_ok=True)
        return str(self.s.model_cache)

    def _load(self, label: str, torch_factory, onnx_factory, fallback):
        if self.s.models != "fallback":
            attempts = []
            if torch_factory and self.s.runtime == "torch" and torch_available():
                attempts.append(("torch", torch_factory))
            if onnx_factory:
                attempts.append(("onnx", onnx_factory))
            errors = []
            for runtime, factory in attempts:
                try:
                    obj = factory()
                    self.runtimes[label] = runtime
                    log.info("loaded %s via %s", label, runtime)
                    return obj
                except Exception as e:  # noqa: BLE001 - any load failure means try the next runtime
                    errors.append(f"{runtime}: {str(e).splitlines()[0] if str(e) else type(e).__name__}")
            if self.s.models == "real":
                raise RuntimeError(f"could not load {label}: {'; '.join(errors) or 'no runtime'}")
            log.warning("could not load %s (%s); using fallback", label, "; ".join(errors))
        self.runtimes[label] = "fallback" if fallback else "off"
        return fallback() if fallback else None

    @cached_property
    def text(self):
        return self._load("text", lambda: SentenceTransformerEmbedder(self.s.text_model),
                          lambda: OnnxTextEmbedder(self.s.text_model, self.cache_dir), HashingTextEmbedder)

    @cached_property
    def clip(self):
        # No fallback: without CLIP, images are found through their caption/filename/colour text only.
        onnx = (lambda: OnnxClipEmbedder(self.cache_dir)) if (self.s.clip_model, self.s.clip_pretrained) == (
            "ViT-B-32", "openai") else None
        return self._load("clip", lambda: ClipEmbedder(self.s.clip_model, self.s.clip_pretrained), onnx, None)

    @cached_property
    def reranker(self):
        onnx_name = "Xenova/" + self.s.rerank_model.split("/")[-1]
        return self._load("reranker", lambda: CrossEncoderReranker(self.s.rerank_model),
                          lambda: OnnxCrossEncoder(onnx_name, self.cache_dir), LexicalOverlapReranker)

    @cached_property
    def transcriber(self) -> Transcriber | None:
        # faster-whisper runs on CTranslate2, not torch.
        t = self._load("whisper", None, lambda: Transcriber(self.s.whisper_model), None)
        if t is not None:
            self.runtimes["whisper"] = "ctranslate2"
        return t

    def describe(self) -> dict:
        return {
            "text_embedder": self.text.name,
            "clip": self.clip.name if self.clip else None,
            "reranker": self.reranker.name,
            "runtimes": dict(self.runtimes),
        }
