"""Relational metadata store: documents, chunks, query log, feedback, clicks.

SQLite locally; PostgreSQL when OMNI_DATABASE_URL is set. The SQL is kept portable
(text ids, no autoincrement) and "?" placeholders are rewritten for psycopg.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, modality TEXT NOT NULL,
        source_path TEXT, media_path TEXT, created_at DOUBLE PRECISION NOT NULL, meta TEXT)""",
    """CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        modality TEXT NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
        page INTEGER, start_sec DOUBLE PRECISION, end_sec DOUBLE PRECISION)""",
    "CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id)",
    """CREATE TABLE IF NOT EXISTS queries (
        id TEXT PRIMARY KEY, ts DOUBLE PRECISION NOT NULL, user_id TEXT, query TEXT NOT NULL,
        modality TEXT, mode TEXT, n_results INTEGER NOT NULL, latency_ms DOUBLE PRECISION NOT NULL,
        top_ids TEXT)""",
    "CREATE INDEX IF NOT EXISTS queries_ts ON queries(ts)",
    """CREATE TABLE IF NOT EXISTS feedback (
        id TEXT PRIMARY KEY, ts DOUBLE PRECISION NOT NULL, user_id TEXT NOT NULL, query_id TEXT,
        chunk_id TEXT NOT NULL, label INTEGER NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS feedback_user ON feedback(user_id)",
    """CREATE TABLE IF NOT EXISTS clicks (
        id TEXT PRIMARY KEY, ts DOUBLE PRECISION NOT NULL, user_id TEXT, query_id TEXT,
        chunk_id TEXT NOT NULL, rank INTEGER)""",
]


def new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class ChunkRow:
    id: str
    doc_id: str
    modality: str
    ordinal: int
    text: str
    page: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None


class Store:
    def __init__(self, sqlite_path: Path | None = None, database_url: str = ""):
        self._lock = threading.RLock()
        self.pg = bool(database_url)
        if self.pg:
            import psycopg

            self.conn = psycopg.connect(database_url, autocommit=True)
        else:
            assert sqlite_path is not None
            self.conn = sqlite3.connect(str(sqlite_path), check_same_thread=False)
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
        for stmt in SCHEMA:
            self._exec(stmt if self.pg else stmt.replace("DOUBLE PRECISION", "REAL"))
        self._commit()

    # ---- low level ---------------------------------------------------------
    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.pg else sql

    def _exec(self, sql: str, params: Iterable[Any] = ()):
        with self._lock:
            return self.conn.execute(self._sql(sql), tuple(params))

    def _many(self, sql: str, rows: list[tuple]):
        with self._lock:
            if self.pg:
                with self.conn.cursor() as cur:
                    cur.executemany(self._sql(sql), rows)
            else:
                self.conn.executemany(sql, rows)

    def _all(self, sql: str, params: Iterable[Any] = ()) -> list[tuple]:
        with self._lock:
            return list(self._exec(sql, params).fetchall())

    def _commit(self) -> None:
        if not self.pg:
            with self._lock:
                self.conn.commit()

    # ---- documents & chunks -----------------------------------------------
    def add_document(self, title: str, modality: str, source_path: str | None, media_path: str | None,
                     meta: dict | None, chunks: list[ChunkRow]) -> str:
        doc_id = chunks[0].doc_id if chunks else new_id()
        self._exec(
            "INSERT INTO documents (id, title, modality, source_path, media_path, created_at, meta) VALUES (?,?,?,?,?,?,?)",
            (doc_id, title, modality, source_path, media_path, time.time(), json.dumps(meta or {})),
        )
        self._many(
            "INSERT INTO chunks (id, doc_id, modality, ordinal, text, page, start_sec, end_sec) VALUES (?,?,?,?,?,?,?,?)",
            [(c.id, c.doc_id, c.modality, c.ordinal, c.text, c.page, c.start_sec, c.end_sec) for c in chunks],
        )
        self._commit()
        return doc_id

    def find_document_by_source(self, source_path: str) -> str | None:
        rows = self._all("SELECT id FROM documents WHERE source_path = ?", (source_path,))
        return rows[0][0] if rows else None

    def delete_document(self, doc_id: str) -> list[str]:
        ids = [r[0] for r in self._all("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
        self._exec("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self._exec("DELETE FROM documents WHERE id = ?", (doc_id,))
        self._commit()
        return ids

    def list_documents(self) -> list[dict]:
        rows = self._all(
            "SELECT d.id, d.title, d.modality, d.source_path, d.media_path, d.created_at, d.meta, "
            "(SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) FROM documents d ORDER BY d.created_at DESC"
        )
        return [
            {"id": r[0], "title": r[1], "modality": r[2], "source_path": r[3], "media_path": r[4],
             "created_at": r[5], "meta": json.loads(r[6] or "{}"), "chunks": r[7]}
            for r in rows
        ]

    def get_document(self, doc_id: str) -> dict | None:
        return next((d for d in self.list_documents() if d["id"] == doc_id), None)

    def iter_chunks(self) -> list[ChunkRow]:
        return [ChunkRow(*r) for r in self._all(
            "SELECT id, doc_id, modality, ordinal, text, page, start_sec, end_sec FROM chunks")]

    def get_chunks(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        out: dict[str, dict] = {}
        for i in range(0, len(ids), 500):
            part = ids[i : i + 500]
            marks = ",".join("?" * len(part))
            rows = self._all(
                "SELECT c.id, c.doc_id, c.modality, c.ordinal, c.text, c.page, c.start_sec, c.end_sec, "
                f"d.title, d.media_path FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks})",
                part,
            )
            for r in rows:
                out[r[0]] = {"chunk_id": r[0], "doc_id": r[1], "modality": r[2], "ordinal": r[3], "text": r[4],
                             "page": r[5], "start_sec": r[6], "end_sec": r[7], "title": r[8], "media_path": r[9]}
        return out

    def counts(self) -> dict:
        rows = self._all("SELECT modality, count(*) FROM chunks GROUP BY modality")
        docs = self._all("SELECT count(*) FROM documents")[0][0]
        return {"documents": docs, "chunks_by_modality": {m: n for m, n in rows}}

    # ---- logging -----------------------------------------------------------
    def log_query(self, user_id: str | None, query: str, modality: str | None, mode: str,
                  n_results: int, latency_ms: float, top_ids: list[str]) -> str:
        qid = new_id()
        self._exec(
            "INSERT INTO queries (id, ts, user_id, query, modality, mode, n_results, latency_ms, top_ids) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (qid, time.time(), user_id, query, modality, mode, n_results, latency_ms, json.dumps(top_ids)),
        )
        self._commit()
        return qid

    def add_feedback(self, user_id: str, chunk_id: str, label: int, query_id: str | None) -> None:
        # One vote per (user, chunk): the latest wins.
        self._exec("DELETE FROM feedback WHERE user_id = ? AND chunk_id = ?", (user_id, chunk_id))
        if label != 0:
            self._exec(
                "INSERT INTO feedback (id, ts, user_id, query_id, chunk_id, label) VALUES (?,?,?,?,?,?)",
                (new_id(), time.time(), user_id, query_id, chunk_id, 1 if label > 0 else -1),
            )
        self._commit()

    def user_feedback(self, user_id: str) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self._all(
            "SELECT chunk_id, label FROM feedback WHERE user_id = ? ORDER BY ts DESC LIMIT 200", (user_id,))]

    def add_click(self, user_id: str | None, chunk_id: str, rank: int | None, query_id: str | None) -> None:
        self._exec(
            "INSERT INTO clicks (id, ts, user_id, query_id, chunk_id, rank) VALUES (?,?,?,?,?,?)",
            (new_id(), time.time(), user_id, query_id, chunk_id, rank),
        )
        self._commit()

    def user_clicked_modalities(self, user_id: str) -> dict[str, int]:
        rows = self._all(
            "SELECT c.modality, count(*) FROM clicks k JOIN chunks c ON c.id = k.chunk_id "
            "WHERE k.user_id = ? GROUP BY c.modality", (user_id,))
        return {m: n for m, n in rows}

    # used by analytics
    def query_rows(self, since_ts: float) -> list[tuple]:
        return self._all(
            "SELECT id, ts, user_id, query, modality, mode, n_results, latency_ms FROM queries WHERE ts >= ? ORDER BY ts",
            (since_ts,),
        )

    def click_rows(self, since_ts: float) -> list[tuple]:
        return self._all("SELECT query_id, chunk_id, rank FROM clicks WHERE ts >= ?", (since_ts,))

    def feedback_rows(self, since_ts: float) -> list[tuple]:
        return self._all("SELECT query_id, chunk_id, label FROM feedback WHERE ts >= ?", (since_ts,))
