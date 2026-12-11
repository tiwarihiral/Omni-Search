"""Dense retrieval: approximate nearest-neighbour indexes.

LocalVectorIndex  - numpy exact search for small collections, switching to a FAISS HNSW
                    graph above `ann_threshold` vectors (sub-linear query time); if FAISS cannot
                    load, a pure-numpy IVF index (k-means inverted lists) is used instead.
PgVectorIndex     - PostgreSQL + pgvector with an HNSW index (cosine distance).

Vectors are L2-normalised, so inner product == cosine similarity.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np

log = logging.getLogger(__name__)


class NumpyIVF:
    """Inverted-file ANN index in pure numpy (the IVF-Flat idea, as in FAISS IndexIVFFlat).

    Train: spherical k-means on a sample gives `nlist` centroids; every vector is stored in the
    inverted list of its nearest centroid.  Search: score the centroids, scan only the `nprobe`
    closest lists exactly.  Cost per query ~ nlist + n * nprobe / nlist instead of n.
    """

    def __init__(self, mat: np.ndarray, nlist: int | None = None, nprobe: int = 16, iters: int = 10, seed: int = 0):
        self.mat = mat
        n = len(mat)
        self.nlist = nlist or max(1, min(4096, int(np.sqrt(n))))
        self.nprobe = nprobe
        rng = np.random.default_rng(seed)
        sample = mat[rng.choice(n, size=min(n, self.nlist * 64), replace=False)]
        cent = sample[rng.choice(len(sample), size=self.nlist, replace=False)].copy()
        for _ in range(iters):
            assign = (sample @ cent.T).argmax(1)
            for c in range(self.nlist):
                members = sample[assign == c]
                if len(members):
                    v = members.sum(0)
                    cent[c] = v / (np.linalg.norm(v) or 1.0)
        self.centroids = cent
        assign = np.empty(n, dtype=np.int64)
        for i in range(0, n, 65536):  # blockwise to bound memory
            assign[i : i + 65536] = (mat[i : i + 65536] @ cent.T).argmax(1)
        order = np.argsort(assign, kind="stable")
        bounds = np.searchsorted(assign[order], np.arange(self.nlist + 1))
        self.lists = [order[bounds[c] : bounds[c + 1]] for c in range(self.nlist)]

    def search(self, q: np.ndarray, k: int):
        """Same contract as faiss: (scores[1, k], ids[1, k]) with -1 padding."""
        cs = self.centroids @ q[0]
        probe = np.argpartition(-cs, min(self.nprobe, self.nlist) - 1)[: self.nprobe]
        cand = np.concatenate([self.lists[c] for c in probe])
        scores = self.mat[cand] @ q[0]
        kk = min(k, len(cand))
        top = np.argpartition(-scores, kk - 1)[:kk] if kk else np.zeros(0, dtype=np.int64)
        top = top[np.argsort(-scores[top], kind="stable")]
        out_s = np.full((1, k), -np.inf, dtype=np.float32)
        out_i = np.full((1, k), -1, dtype=np.int64)
        out_s[0, :kk], out_i[0, :kk] = scores[top], cand[top]
        return out_s, out_i


class LocalVectorIndex:
    def __init__(self, dim: int, path: Path | None = None, ann_threshold: int = 20_000,
                 hnsw_m: int = 32, ef_search: int = 128, model: str = ""):
        self.dim = dim
        self.model = model  # vectors from a different model live in a different space: never mix
        self.path = path
        self.ann_threshold = ann_threshold
        self.hnsw_m, self.ef_search = hnsw_m, ef_search
        self.ids: list[str] = []
        self.pos: dict[str, int] = {}
        self.mat = np.zeros((0, dim), dtype=np.float32)
        self._ann = None
        self._ann_dirty = True
        if path and path.exists():
            self._load()

    def __len__(self) -> int:
        return len(self.ids)

    # ---- persistence -------------------------------------------------------
    def _load(self) -> None:
        data = np.load(self.path, allow_pickle=False)
        mat = data["mat"].astype(np.float32)
        stored = str(data["model"]) if "model" in data.files else ""
        if mat.shape[1] != self.dim or stored != self.model:
            log.warning("vector file %s was built with %r (dim %d), now using %r (dim %d); re-embedding",
                        self.path, stored, mat.shape[1], self.model, self.dim)
            return
        self.ids = [str(x) for x in data["ids"]]
        self.pos = {d: i for i, d in enumerate(self.ids)}
        self.mat = mat

    def save(self) -> None:
        if self.path:
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.array(self.ids, dtype=str), mat=self.mat, model=np.array(self.model))
            tmp.replace(self.path)

    # ---- mutation ----------------------------------------------------------
    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        if not ids:
            return
        vecs = np.asarray(vecs, dtype=np.float32).reshape(len(ids), self.dim)
        self.remove([i for i in ids if i in self.pos])
        start = len(self.ids)
        self.ids.extend(ids)
        self.pos.update({d: start + j for j, d in enumerate(ids)})
        self.mat = np.vstack([self.mat, vecs]) if len(self.mat) else vecs.copy()
        self._ann_dirty = True

    def remove(self, ids: Iterable[str]) -> None:
        drop = {self.pos[i] for i in ids if i in self.pos}
        if not drop:
            return
        keep = [j for j in range(len(self.ids)) if j not in drop]
        self.ids = [self.ids[j] for j in keep]
        self.mat = self.mat[keep]
        self.pos = {d: i for i, d in enumerate(self.ids)}
        self._ann_dirty = True

    def get(self, ids: Iterable[str]) -> np.ndarray:
        rows = [self.pos[i] for i in ids if i in self.pos]
        return self.mat[rows] if rows else np.zeros((0, self.dim), dtype=np.float32)

    # ---- search ------------------------------------------------------------
    def _ensure_ann(self):
        if not self._ann_dirty:
            return self._ann
        self._ann = None
        if len(self.ids) >= self.ann_threshold:
            try:
                import faiss

                index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 200
                index.add(self.mat)
                index.hnsw.efSearch = self.ef_search
                self._ann = index
            except (ImportError, OSError) as e:  # missing, or its DLL blocked by OS policy
                log.warning("faiss unavailable (%s); using numpy IVF for %d vectors", e, len(self.ids))
                self._ann = NumpyIVF(self.mat)
        self._ann_dirty = False
        return self._ann

    def search(self, q: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self.ids or k <= 0:
            return []
        q = np.asarray(q, dtype=np.float32).reshape(1, self.dim)
        ann = self._ensure_ann()
        if ann is not None:
            # Oversample when filtering, since HNSW/IVF cannot apply the filter during traversal.
            fetch = min(len(self.ids), k if allowed is None else max(k * 10, 200))
            scores, idx = ann.search(q, fetch)
            out = [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]
            if allowed is not None:
                out = [x for x in out if x[0] in allowed]
            return out[:k]
        scores = self.mat @ q[0]
        if allowed is not None:
            mask = np.fromiter((d in allowed for d in self.ids), dtype=bool, count=len(self.ids))
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(self.ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])]


class PgVectorIndex:
    """One table per vector space: (id text primary key, embedding vector(dim)) + HNSW index."""

    def __init__(self, dsn: str, space: str, dim: int, model: str = ""):
        import psycopg
        from pgvector.psycopg import register_vector

        self.dim = dim
        # One table per (space, model): switching models starts a fresh table instead of mixing spaces.
        import hashlib

        self.table = f"vec_{space}_{hashlib.sha1(model.encode()).hexdigest()[:8]}"
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {self.table} (id text PRIMARY KEY, embedding vector({dim}))")
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
            f"USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        )

    def __len__(self) -> int:
        return int(self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0])

    def save(self) -> None:  # durable on write
        pass

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, embedding) VALUES (%s, %s) "
                f"ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding",
                [(i, np.asarray(v, dtype=np.float32)) for i, v in zip(ids, vecs)],
            )

    def remove(self, ids: Iterable[str]) -> None:
        self.conn.execute(f"DELETE FROM {self.table} WHERE id = ANY(%s)", (list(ids),))

    def get(self, ids: Iterable[str]) -> np.ndarray:
        ids = list(ids)
        rows = self.conn.execute(f"SELECT embedding FROM {self.table} WHERE id = ANY(%s)", (ids,)).fetchall()
        return np.array([r[0] for r in rows], dtype=np.float32).reshape(-1, self.dim)

    def search(self, q: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = np.asarray(q, dtype=np.float32)
        self.conn.execute("SET hnsw.ef_search = 100")
        if allowed is None:
            rows = self.conn.execute(
                f"SELECT id, 1 - (embedding <=> %s) FROM {self.table} ORDER BY embedding <=> %s LIMIT %s",
                (q, q, k),
            ).fetchall()
        else:
            rows = self.conn.execute(
                f"SELECT id, 1 - (embedding <=> %s) FROM {self.table} WHERE id = ANY(%s) "
                f"ORDER BY embedding <=> %s LIMIT %s",
                (q, list(allowed), q, k),
            ).fetchall()
        return [(r[0], float(r[1])) for r in rows]
