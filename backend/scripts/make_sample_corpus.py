"""Generate a small multimodal demo corpus + relevance judgements.

  python scripts/make_sample_corpus.py [out_dir]     (default: ../sample_data)

Creates text notes, a multi-page PDF, synthetic images (some with opaque file names so
only CLIP can find them) and an audio clip with a timestamped transcript sidecar.
Also writes queries.json: graded qrels keyed by file name, or "file.pdf#page" for PDFs.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path

TEXTS = {
    "database_indexing.md": """# Database indexing
An index is an auxiliary data structure that lets the database find rows without scanning the whole table.
Most relational systems use B-tree indexes, which keep keys sorted and give logarithmic lookups and efficient range scans.
Hash indexes answer equality predicates in constant time but cannot serve range queries or ORDER BY.
A composite index on (customer_id, created_at) helps queries that filter on customer_id and sort by created_at,
because of the leftmost-prefix rule. Covering indexes include every column a query needs, so the engine can answer
from the index alone (an index-only scan). Indexes speed up reads but slow down writes, since every INSERT and
UPDATE must maintain them, and they consume disk space. Use EXPLAIN ANALYZE to check that the planner actually uses
an index; low-selectivity columns such as boolean flags rarely benefit.""",
    "query_optimization.md": """# Making slow SQL queries fast
When a report takes minutes, start with the execution plan. Sequential scans over millions of rows usually mean a
missing index on the filtered column. Rewrite correlated subqueries as joins, avoid SELECT *, and keep statistics fresh
with ANALYZE so the planner estimates cardinality correctly. Partitioning large tables by date lets the planner prune
partitions. Caching hot results in Redis and batching writes also reduce latency.""",
    "transformers_attention.md": """# Attention and transformers
The transformer architecture replaced recurrence with self-attention: every token computes a weighted average of all
other tokens, with weights from the softmax of scaled dot products between queries and keys. Multi-head attention lets
the model attend to different relationships at once. Positional encodings inject order information. Pretrained
encoders such as BERT produce contextual embeddings used for semantic search and classification.""",
    "vector_search.md": """# Vector search and approximate nearest neighbours
Semantic search encodes documents and queries as dense vectors and returns the nearest neighbours by cosine similarity.
Exact search is linear in collection size, so large systems use approximate nearest neighbour (ANN) indexes.
HNSW builds a hierarchical navigable small-world graph and searches it greedily; IVF clusters vectors and probes only a
few clusters; product quantization compresses vectors to save memory. pgvector adds HNSW and IVFFlat indexes to
PostgreSQL. Recall can be traded against latency with parameters such as ef_search.""",
    "sourdough_baking.md": """# Baking sourdough bread
Feed the starter the night before so it is active and bubbly. Mix flour and water and let the dough rest (autolyse)
before adding salt and levain. Perform stretch and folds every thirty minutes during bulk fermentation, then shape,
proof in a banneton overnight in the fridge, and bake in a preheated Dutch oven at 250 C with the lid on for steam.""",
    "mars_exploration.md": """# Exploring Mars
Rovers such as Curiosity and Perseverance study the geology of Mars, searching for signs of ancient microbial life in
dried lake beds like Jezero crater. Perseverance caches rock cores for a future sample-return mission, and the
Ingenuity helicopter demonstrated powered flight in the thin Martian atmosphere.""",
    "marathon_training.md": """# Training for a marathon
Build weekly mileage gradually, by no more than about ten percent a week. Most runs should be easy and conversational;
add one tempo run and one interval session per week. The long run grows to around 32 km three weeks before race day,
followed by a taper. Practise fuelling with gels during long runs to avoid hitting the wall.""",
    "car_maintenance.md": """# Keeping your car healthy
Change the engine oil every 10,000 km, rotate the tyres to even out wear, and check tyre pressure monthly. Replace brake
pads when they squeal, and flush the coolant every few years. A red warning light on the dashboard means stop safely.""",
}

PDF_PAGES = [
    ("Introduction to Data Systems",
     "This handbook covers storage engines, transactions and retrieval. Chapter one describes how data is laid out "
     "on disk in pages and how the buffer pool caches them in memory."),
    ("Transactions",
     "ACID transactions guarantee atomicity, consistency, isolation and durability. Write-ahead logging makes commits "
     "durable, and multi-version concurrency control lets readers proceed without blocking writers."),
    ("Indexing Structures",
     "Database indexing is the main tool for fast lookups. A B+ tree index stores keys in sorted leaf pages linked for "
     "range scans. LSM trees buffer writes in memory and merge sorted runs, favouring write-heavy workloads. Inverted "
     "indexes map each term to the documents containing it and power full-text search with BM25 ranking."),
    ("Replication and Sharding",
     "Leader-follower replication copies the write-ahead log to replicas. Sharding partitions data by key range or hash "
     "so that the system scales horizontally across many machines."),
]

AUDIO_TRANSCRIPT = [
    (0.0, 9.5, "Welcome to the data podcast. Today we talk about building a search engine."),
    (9.5, 21.0, "The first step is tokenization and an inverted index, which gives you keyword search with BM25."),
    (21.0, 33.0, "Keyword search misses synonyms, so we add embeddings and vector similarity for semantic search."),
    (33.0, 46.0, "Combining both, called hybrid search, with reciprocal rank fusion usually beats either alone."),
    (46.0, 58.0, "Finally a cross-encoder reranker reads the query and passage together to reorder the top results."),
]

QUERIES = [
    {"id": "q1", "query": "Where does this document discuss database indexing?",
     "qrels": {"handbook.pdf#3": 3, "database_indexing.md": 3, "query_optimization.md": 1}},
    {"id": "q2", "query": "how do I make lookups in a big table faster",
     "qrels": {"database_indexing.md": 3, "query_optimization.md": 2, "handbook.pdf#3": 2}},
    {"id": "q3", "query": "Find the image showing a red car near a building",
     "qrels": {"IMG_0001.png": 3, "red_sports_car.png": 2}},
    {"id": "q4", "query": "approximate nearest neighbour graph index",
     "qrels": {"vector_search.md": 3}},
    {"id": "q5", "query": "combining keyword and semantic search",
     "qrels": {"search_podcast.wav": 3, "vector_search.md": 1}},
    {"id": "q6", "query": "self-attention in neural networks", "qrels": {"transformers_attention.md": 3}},
    {"id": "q7", "query": "robot exploring another planet", "qrels": {"mars_exploration.md": 3}},
    {"id": "q8", "query": "a sunny beach with the ocean", "qrels": {"IMG_0002.png": 3}},
    {"id": "q9", "query": "write-ahead log durability", "qrels": {"handbook.pdf#2": 3, "handbook.pdf#4": 1}},
    {"id": "q10", "query": "preparing for a long distance running race", "qrels": {"marathon_training.md": 3}},
    {"id": "q11", "query": "how to bake bread at home", "qrels": {"sourdough_baking.md": 3}},
    {"id": "q12", "query": "green trees in a forest", "qrels": {"IMG_0003.png": 3}},
    # vector_db_lecture.wav is real speech made by scripts/make_speech_sample.ps1 (Whisper transcribes it).
    {"id": "q13", "query": "how does product quantization save memory",
     "qrels": {"vector_db_lecture.wav": 3, "vector_search.md": 2}},
]


def make_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("Data Systems Handbook")
    w, h = A4
    for title, body in PDF_PAGES:
        c.setFont("Helvetica-Bold", 18)
        c.drawString(60, h - 80, title)
        c.setFont("Helvetica", 11)
        y, line = h - 120, ""
        for word in body.split():
            if c.stringWidth(line + " " + word, "Helvetica", 11) > w - 120:
                c.drawString(60, y, line)
                y, line = y - 16, word
            else:
                line = (line + " " + word).strip()
        c.drawString(60, y, line)
        c.showPage()
    c.save()


def make_images(out: Path) -> None:
    from PIL import Image, ImageDraw

    def car(d: ImageDraw.ImageDraw, x: int, y: int, colour) -> None:
        d.rounded_rectangle([x, y, x + 220, y + 60], 18, fill=colour)
        d.polygon([(x + 50, y), (x + 80, y - 45), (x + 160, y - 45), (x + 190, y)], fill=colour)
        d.polygon([(x + 62, y - 4), (x + 86, y - 38), (x + 120, y - 38), (x + 120, y - 4)], fill=(170, 210, 240))
        for cx in (x + 50, x + 170):
            d.ellipse([cx - 25, y + 35, cx + 25, y + 85], fill=(25, 25, 25))
            d.ellipse([cx - 10, y + 50, cx + 10, y + 70], fill=(160, 160, 160))

    # IMG_0001: red car parked in front of a tall building (opaque name: only CLIP can find it)
    im = Image.new("RGB", (512, 384), (150, 200, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([250, 30, 470, 330], fill=(120, 120, 130))
    for r in range(8):
        for col in range(5):
            d.rectangle([265 + col * 41, 45 + r * 34, 290 + col * 41, 68 + r * 34], fill=(240, 230, 150))
    d.rectangle([0, 330, 512, 384], fill=(70, 70, 70))
    car(d, 40, 270, (210, 25, 30))
    im.save(out / "IMG_0001.png")

    # IMG_0002: beach with sun and ocean
    im = Image.new("RGB", (512, 384), (120, 190, 250))
    d = ImageDraw.Draw(im)
    d.ellipse([380, 30, 460, 110], fill=(255, 220, 40))
    d.rectangle([0, 200, 512, 290], fill=(20, 90, 190))
    d.rectangle([0, 290, 512, 384], fill=(235, 210, 150))
    im.save(out / "IMG_0002.png")

    # IMG_0003: forest of green trees
    im = Image.new("RGB", (512, 384), (200, 230, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 300, 512, 384], fill=(70, 140, 50))
    for x in range(20, 512, 70):
        d.rectangle([x + 22, 240, x + 38, 310], fill=(100, 60, 20))
        d.polygon([(x, 250), (x + 30, 80), (x + 60, 250)], fill=(30, 120, 40))
    im.save(out / "IMG_0003.png")

    # Descriptive file name + caption sidecar (findable lexically too)
    im = Image.new("RGB", (512, 384), (235, 235, 235))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 320, 512, 384], fill=(60, 60, 60))
    car(d, 140, 260, (230, 30, 30))
    im.save(out / "red_sports_car.png")
    (out / "red_sports_car.txt").write_text("A red sports car on an empty road.", encoding="utf-8")

    im = Image.new("RGB", (512, 384), (20, 20, 60))
    d = ImageDraw.Draw(im)
    d.ellipse([180, 110, 340, 270], fill=(200, 80, 50))
    for sx, sy in [(40, 40), (90, 300), (450, 60), (400, 320), (250, 30)]:
        d.ellipse([sx, sy, sx + 4, sy + 4], fill=(255, 255, 255))
    im.save(out / "mars_planet.png")


def make_audio(out: Path) -> None:
    """A quiet tone (stand-in for speech) + transcript sidecar; whisper is used for real recordings."""
    rate, secs = 16000, 58
    with wave.open(str(out / "search_podcast.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(800 * math.sin(2 * math.pi * 220 * i / rate)))
                               for i in range(rate * secs)))
    (out / "search_podcast.transcript.json").write_text(json.dumps(AUDIO_TRANSCRIPT, indent=1), encoding="utf-8")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, body in TEXTS.items():
        (out / name).write_text(body.strip() + "\n", encoding="utf-8")
    make_pdf(out / "handbook.pdf")
    make_images(out)
    make_audio(out)
    (out.parent / "queries.json").write_text(json.dumps(QUERIES, indent=2), encoding="utf-8")
    print(f"wrote sample corpus to {out} and qrels to {out.parent / 'queries.json'}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[2] / "sample_data" / "corpus"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
