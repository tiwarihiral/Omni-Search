"""The search engine: ingestion, hybrid retrieval, fusion, reranking, personalisation.

Query pipeline
  1. candidate generation (in parallel conceptually):
       bm25  - lexical index over all chunk text (incl. image captions / transcripts)
       dense - MiniLM query vector (Rocchio-adjusted by the user's feedback) vs text chunks
       clip  - CLIP text-tower query vector vs CLIP image embeddings
  2. Reciprocal Rank Fusion of the lists
  3. personalisation: per-user boosts from explicit feedback and click history
  4. cross-encoder reranking of the top text candidates (slot-preserving, see _rerank)
  5. snippet + citation (page for PDFs, timestamp for audio), query logged for analytics
"""
from __future__ import annotations

import logging
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .bm25 import BM25Index, OpenSearchIndex
from .config import Settings
from .embeddings import Models, l2_normalize
from .fusion import rrf
from .ingest import IngestError, Parsed, parse_file
from .store import ChunkRow, Store, new_id
from .text import tokenize
from .vectors import LocalVectorIndex, PgVectorIndex

log = logging.getLogger(__name__)

MODES = ("hybrid", "bm25", "dense")
MODALITIES = ("text", "pdf", "image", "audio")

# Rocchio weights: q' = a*q + b*mean(relevant) - c*mean(non-relevant)
ROCCHIO = (1.0, 0.6, 0.25)
CLIP_MARGIN = 0.05


def _fmt_ts(sec: float | None) -> str:
    if sec is None:
        return ""
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def make_snippet(text: str, query: str, width: int = 40) -> str:
    """Window of `width` words containing the most query terms."""
    words = text.split()
    if len(words) <= width:
        return text
    q = set(tokenize(query))
    hits = [1 if set(tokenize(w)) & q else 0 for w in words]
    best, best_i, cur = -1, 0, sum(hits[:width])
    for i in range(len(words) - width + 1):
        if i:
            cur += hits[i + width - 1] - hits[i - 1]
        if cur > best:
            best, best_i = cur, i
    s = " ".join(words[best_i : best_i + width])
    return ("… " if best_i else "") + s + (" …" if best_i + width < len(words) else "")


class SearchEngine:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.s.ensure_dirs()
        self.lock = threading.RLock()
        self.models = Models(self.s)
        self.store = Store(self.s.sqlite_path, self.s.database_url)

        self.lexical = OpenSearchIndex(self.s.opensearch_url) if self.s.opensearch_url else BM25Index()
        self.text_vec = self._vector_index("text", self.models.text.dim, self.models.text.name)
        clip = self.models.clip
        self.image_vec = self._vector_index("image", clip.dim, clip.name) if clip else None

        self.chunk_modality: dict[str, str] = {}
        self._reconcile()

    def _vector_index(self, space: str, dim: int, model: str):
        if self.s.vector_backend == "pgvector":
            return PgVectorIndex(self.s.database_url, space, dim, model)
        return LocalVectorIndex(dim, self.s.data_dir / f"vectors_{space}.npz", model=model)

    def _reconcile(self) -> None:
        """Bring in-memory/derived indexes in line with the metadata store (startup, model swap)."""
        chunks = self.store.iter_chunks()
        self.chunk_modality = {c.id: c.modality for c in chunks}
        if isinstance(self.lexical, BM25Index):
            self.lexical.add((c.id, c.text) for c in chunks)
        local = isinstance(self.text_vec, LocalVectorIndex)
        missing = [c for c in chunks if c.id not in self.text_vec.pos] if local else []
        if missing:
            log.info("embedding %d chunks missing from the text vector index", len(missing))
            for i in range(0, len(missing), 256):
                part = missing[i : i + 256]
                self.text_vec.add([c.id for c in part], self.models.text.encode([c.text for c in part]))
            self.text_vec.save()
        if self.image_vec is not None and isinstance(self.image_vec, LocalVectorIndex):
            img_missing = [c for c in chunks if c.modality == "image" and c.id not in self.image_vec.pos]
            if img_missing:
                docs = {d["id"]: d for d in self.store.list_documents()}
                ids, paths = [], []
                for c in img_missing:
                    media = docs.get(c.doc_id, {}).get("media_path")
                    if media and (self.s.media_dir / media).exists():
                        ids.append(c.id)
                        paths.append(self.s.media_dir / media)
                if ids:
                    self.image_vec.add(ids, self.models.clip.encode_images(paths))
                    self.image_vec.save()

    # ------------------------------------------------------------------ ingest
    def ingest_path(self, path: Path, *, original_name: str | None = None) -> dict:
        path = Path(path)
        source = str(original_name or path.resolve())
        parsed: Parsed = parse_file(path, chunk_size=self.s.chunk_words, overlap=self.s.chunk_overlap,
                                    transcriber=lambda: self.models.transcriber)
        if not parsed.pieces:
            raise IngestError("no text could be extracted from this file")
        with self.lock:
            old = self.store.find_document_by_source(source)
            if old:
                self.delete_document(old)
            doc_id = new_id()
            media_name = f"{doc_id}{path.suffix.lower()}"
            shutil.copyfile(path, self.s.media_dir / media_name)
            rows = [ChunkRow(f"{doc_id}:{i}", doc_id, parsed.modality, i, p.text, p.page, p.start_sec, p.end_sec)
                    for i, p in enumerate(parsed.pieces)]
            self.store.add_document(parsed.title, parsed.modality, source, media_name, parsed.meta, rows)

            ids = [r.id for r in rows]
            self.lexical.add((r.id, r.text) for r in rows)
            self.text_vec.add(ids, self.models.text.encode([r.text for r in rows]))
            self.text_vec.save()
            if parsed.image_path is not None and self.image_vec is not None:
                self.image_vec.add(ids[:1], self.models.clip.encode_images([parsed.image_path]))
                self.image_vec.save()
            self.chunk_modality.update({i: parsed.modality for i in ids})
        return {"id": doc_id, "title": parsed.title, "modality": parsed.modality,
                "chunks": len(rows), "meta": parsed.meta}

    def ingest_dir(self, root: Path) -> tuple[list[dict], list[dict]]:
        done, failed = [], []
        for p in sorted(Path(root).rglob("*")):
            if not p.is_file() or p.name.endswith((".transcript.json",)) or (
                p.suffix == ".txt" and any(p.with_suffix(e).exists() for e in (".png", ".jpg", ".jpeg", ".webp"))
            ):
                continue  # sidecars are read alongside their media file
            try:
                done.append(self.ingest_path(p))
            except IngestError as e:
                failed.append({"path": str(p), "error": str(e)})
        return done, failed

    def delete_document(self, doc_id: str) -> bool:
        with self.lock:
            doc = self.store.get_document(doc_id)
            if not doc:
                return False
            ids = self.store.delete_document(doc_id)
            self.lexical.remove(ids)
            self.text_vec.remove(ids)
            self.text_vec.save()
            if self.image_vec is not None:
                self.image_vec.remove(ids)
                self.image_vec.save()
            for i in ids:
                self.chunk_modality.pop(i, None)
            if doc.get("media_path"):
                (self.s.media_dir / doc["media_path"]).unlink(missing_ok=True)
            return True

    # ------------------------------------------------------------- personalise
    def _rocchio(self, q: np.ndarray, index, feedback: list[tuple[str, int]]) -> np.ndarray:
        if index is None or not feedback:
            return q
        a, b, c = ROCCHIO
        pos = index.get([cid for cid, lab in feedback if lab > 0])
        neg = index.get([cid for cid, lab in feedback if lab < 0])
        if not len(pos) and not len(neg):
            return q
        out = a * q
        if len(pos):
            out = out + b * pos.mean(axis=0)
        if len(neg):
            out = out - c * neg.mean(axis=0)
        return l2_normalize(out[None, :])[0]

    # ------------------------------------------------------------------ search
    def search(self, query: str, *, k: int = 10, modalities: list[str] | None = None, mode: str = "hybrid",
               rerank: bool = True, user_id: str | None = None, personalize: bool = True,
               log_query: bool = True) -> dict:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        query = query.strip()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        mods = [m for m in (modalities or []) if m in MODALITIES]
        n = max(self.s.candidates, k)

        with self.lock:
            allowed = None
            if mods and set(mods) != set(MODALITIES):
                allowed = {cid for cid, m in self.chunk_modality.items() if m in mods}
            feedback = self.store.user_feedback(user_id) if (user_id and personalize) else []

            lists: dict[str, list[str]] = {}
            raw: dict[str, dict[str, float]] = {}

            def run(name, fn):
                t = time.perf_counter()
                hits = fn()
                timings[name] = round((time.perf_counter() - t) * 1000, 2)
                if hits:
                    lists[name] = [h[0] for h in hits]
                    raw[name] = dict(hits)

            if query and mode in ("hybrid", "bm25"):
                run("bm25", lambda: self.lexical.search(query, n, allowed))
            if query and mode in ("hybrid", "dense"):
                emb = self.models.text

                def dense():
                    qv = self._rocchio(emb.encode([query])[0], self.text_vec, feedback)
                    return [h for h in self.text_vec.search(qv, n, allowed) if h[1] >= emb.min_score]

                run("dense", dense)
                if self.image_vec is not None and len(self.image_vec) and (not mods or "image" in mods):
                    clip = self.models.clip

                    def clip_search():
                        qv = self._rocchio(clip.encode_text([query])[0], self.image_vec, feedback)
                        # CLIP cosines are compressed: besides an absolute floor, keep only images
                        # close to the best match, or every query "matches" some picture weakly.
                        hits = self.image_vec.search(qv, n)
                        floor = max(clip.min_score, hits[0][1] - CLIP_MARGIN) if hits else 0
                        return [h for h in hits if h[1] >= floor]

                    run("clip", clip_search)

            t = time.perf_counter()
            fused = rrf(lists, k=self.s.rrf_k)
            fused = self._personal_boost(fused, user_id, feedback) if (user_id and personalize) else fused
            timings["fusion"] = round((time.perf_counter() - t) * 1000, 2)

            top = fused[: max(self.s.rerank_top, k)]
            meta = self.store.get_chunks([d for d, _, _ in top])
            top = [x for x in top if x[0] in meta]
            rerank_scores: dict[str, float] = {}
            if rerank and query and top:
                t = time.perf_counter()
                top, rerank_scores = self._rerank(query, top, meta)
                timings["rerank"] = round((time.perf_counter() - t) * 1000, 2)

        results = [self._shape(doc, score, ranks, meta[doc], query, raw, rerank_scores.get(doc))
                   for doc, score, ranks in top[:k]]
        latency = round((time.perf_counter() - t0) * 1000, 2)
        timings["total"] = latency
        qid = None
        if log_query and query:
            qid = self.store.log_query(user_id, query, ",".join(mods) or None, mode, len(results), latency,
                                       [r["chunk_id"] for r in results])
        return {"query_id": qid, "query": query, "mode": mode, "results": results, "timings_ms": timings,
                "personalized": bool(feedback) or bool(user_id and personalize),
                "total_candidates": len(fused)}

    def _personal_boost(self, fused, user_id, feedback):
        """Multiply RRF scores: x1.5 for chunks the user marked relevant, x0.3 for non-relevant,
        and up to x1.15 for the modality they click most (a soft preference, never a filter)."""
        votes = dict(feedback)
        mod_clicks = self.store.user_clicked_modalities(user_id)
        total = sum(mod_clicks.values())
        out = []
        for doc, score, ranks in fused:
            f = 1.0
            if votes.get(doc, 0) > 0:
                f *= 1.5
            elif votes.get(doc, 0) < 0:
                f *= 0.3
            if total >= 3:
                f *= 1 + 0.15 * mod_clicks.get(self.chunk_modality.get(doc, ""), 0) / total
            out.append((doc, score * f, ranks))
        return sorted(out, key=lambda x: (-x[1], x[0]))

    def _rerank(self, query, top, meta):
        """Cross-encoder rerank, slot-preserving across modalities.

        A text cross-encoder cannot score an image, and its logits are not comparable to CLIP
        similarities. So images keep the positions fusion gave them and the text-bearing
        candidates are re-ordered among the remaining positions by cross-encoder score.
        """
        text_idx = [i for i, (d, _, _) in enumerate(top) if meta[d]["modality"] != "image"]
        if not text_idx:
            return top, {}
        passages = [f"{meta[top[i][0]]['title']}. {meta[top[i][0]]['text']}" for i in text_idx]
        scores = self.models.reranker.score(query, passages)
        order = [text_idx[j] for j in np.argsort(-scores, kind="stable")]
        new_top = list(top)
        for slot, src in zip(text_idx, order):
            new_top[slot] = top[src]
        return new_top, {top[i][0]: float(s) for i, s in zip(text_idx, scores)}

    def _shape(self, doc, score, ranks, m, query, raw, rerank_score):
        citation = m["title"]
        if m["page"] is not None:
            citation += f", p. {m['page']}"
        if m["start_sec"] is not None:
            citation += f" @ {_fmt_ts(m['start_sec'])}–{_fmt_ts(m['end_sec'])}"
        media_url = f"/media/{m['media_path']}" if m["media_path"] else None
        if media_url and m["page"] is not None:
            media_url += f"#page={m['page']}"
        elif media_url and m["start_sec"] is not None:
            media_url += f"#t={int(m['start_sec'])}"
        return {
            "chunk_id": doc, "doc_id": m["doc_id"], "title": m["title"], "modality": m["modality"],
            "snippet": make_snippet(m["text"], query), "page": m["page"], "start_sec": m["start_sec"],
            "end_sec": m["end_sec"], "citation": citation, "media_url": media_url,
            "score": round(score, 6), "highlight_terms": sorted(set(tokenize(query))),
            "signals": {name: {"rank": r, "score": round(raw[name][doc], 4)} for name, r in ranks.items()}
            | ({"rerank": {"score": round(rerank_score, 4)}} if rerank_score is not None else {}),
        }

    def search_by_image(self, image_path: Path, k: int = 10) -> dict:
        """Query-by-example: CLIP image embedding vs. the image index (visually similar images)."""
        if self.image_vec is None:
            raise RuntimeError("image search needs the CLIP model, which is not loaded")
        t0 = time.perf_counter()
        qv = self.models.clip.encode_images([image_path])[0]
        hits = self.image_vec.search(qv, k)
        meta = self.store.get_chunks([h[0] for h in hits])
        results = [self._shape(d, s, {"clip": i + 1}, meta[d], "", {"clip": dict(hits)}, None)
                   for i, (d, s) in enumerate(hits) if d in meta]
        latency = round((time.perf_counter() - t0) * 1000, 2)
        qid = self.store.log_query(None, f"[image] {image_path.name}", "image", "image", len(results), latency,
                                   [r["chunk_id"] for r in results])
        return {"query_id": qid, "query": image_path.name, "mode": "image", "results": results,
                "timings_ms": {"total": latency}, "personalized": False, "total_candidates": len(hits)}

    # -------------------------------------------------------------- feedback
    def feedback(self, user_id: str, chunk_id: str, label: int, query_id: str | None = None) -> None:
        if chunk_id not in self.chunk_modality:
            raise KeyError(chunk_id)
        self.store.add_feedback(user_id, chunk_id, label, query_id)

    def click(self, user_id: str | None, chunk_id: str, rank: int | None, query_id: str | None) -> None:
        self.store.add_click(user_id, chunk_id, rank, query_id)

    def stats(self) -> dict:
        return self.store.counts() | {
            "models": self.models.describe(),
            "lexical_backend": type(self.lexical).__name__,
            "vector_backend": type(self.text_vec).__name__,
            "text_vectors": len(self.text_vec),
            "image_vectors": len(self.image_vec) if self.image_vec is not None else 0,
        }
