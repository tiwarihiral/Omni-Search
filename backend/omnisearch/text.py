"""Tokenisation and chunking shared by every modality."""
from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stop-word list; enough to keep BM25 from rewarding glue words.
STOPWORDS = frozenset(
    """a an and are as at be by for from has have he her his i in is it its of on or our she
    that the their them they this to was we were what when where which who will with you your
    does do did how find show me about""".split()
)


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if keep_stopwords:
        return toks
    return [t for t in toks if t not in STOPWORDS]


@dataclass
class Chunk:
    text: str
    start_word: int
    end_word: int


def chunk_words(text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split text into overlapping windows of `size` words.

    Overlap keeps a sentence that straddles a boundary retrievable from either side.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(Chunk(" ".join(words[start:end]), start, end))
        if end == len(words):
            break
        start += step
    return chunks
