"""Turn files into searchable chunks.

text  (.txt .md)              -> overlapping word windows
pdf                           -> per-page extraction, windows never cross pages (page citations)
image (.jpg .png .webp ...)   -> one chunk; text = filename + EXIF + sidecar caption + colour words,
                                 vector = CLIP image embedding
audio (.wav .mp3 .m4a ...)    -> whisper transcript, grouped into ~30 s timestamped chunks
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import chunk_words

TEXT_EXT = {".txt", ".md", ".markdown", ".rst"}
PDF_EXT = {".pdf"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


class IngestError(Exception):
    pass


@dataclass
class Piece:
    text: str
    page: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None


@dataclass
class Parsed:
    title: str
    modality: str
    pieces: list[Piece]
    meta: dict = field(default_factory=dict)
    image_path: Path | None = None  # set for images, embedded with CLIP


def modality_of(path: Path) -> str:
    ext = path.suffix.lower()
    for name, exts in (("text", TEXT_EXT), ("pdf", PDF_EXT), ("image", IMAGE_EXT), ("audio", AUDIO_EXT)):
        if ext in exts:
            return name
    raise IngestError(f"unsupported file type: {ext or path.name}")


def _title(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip() or path.name


def parse_text(path: Path, size: int, overlap: int) -> Parsed:
    body = path.read_text(encoding="utf-8", errors="replace")
    first = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
    title = first[:120] if first else _title(path)
    pieces = [Piece(c.text) for c in chunk_words(body, size, overlap)]
    return Parsed(title, "text", pieces, {"words": len(body.split())})


def parse_pdf(path: Path, size: int, overlap: int) -> Parsed:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"cannot read PDF: {e}") from e
    pieces: list[Piece] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        # Chunk per page so every hit can cite an exact page number.
        pieces.extend(Piece(c.text, page=page_no) for c in chunk_words(text, size, overlap))
    meta = {"pages": len(reader.pages)}
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or _title(path)
    if not pieces:
        meta["warning"] = "no extractable text (scanned PDF?)"
    return Parsed(str(title), "pdf", pieces, meta)


_COLOURS = {
    "red": (200, 40, 40), "orange": (240, 140, 30), "yellow": (240, 220, 50), "green": (50, 160, 60),
    "blue": (40, 80, 200), "purple": (130, 60, 170), "pink": (240, 150, 190), "brown": (120, 80, 40),
    "black": (20, 20, 20), "white": (240, 240, 240), "gray": (128, 128, 128),
}


def _colour_words(img) -> list[str]:
    """Names of the dominant colours (cheap, lets lexical search say 'red' without CLIP)."""
    import numpy as np

    px = np.asarray(img.convert("RGB").resize((32, 32)), dtype=np.int32).reshape(-1, 3)
    names = list(_COLOURS)
    palette = np.array([_COLOURS[n] for n in names], dtype=np.int32)
    nearest = ((px[:, None, :] - palette[None, :, :]) ** 2).sum(-1).argmin(1)
    counts = {names[i]: int(c) for i, c in zip(*np.unique(nearest, return_counts=True))}
    total = len(px)
    return [n for n, c in sorted(counts.items(), key=lambda x: -x[1]) if c / total >= 0.12][:3]


def parse_image(path: Path) -> Parsed:
    from PIL import ExifTags, Image

    try:
        img = Image.open(path)
        img.load()
    except Exception as e:  # noqa: BLE001
        raise IngestError(f"cannot read image: {e}") from e
    parts = [_title(path)]
    exif = img.getexif() if hasattr(img, "getexif") else {}
    for tag, value in (exif or {}).items():
        if ExifTags.TAGS.get(tag) in {"ImageDescription", "XPSubject", "XPTitle", "XPKeywords", "Artist"}:
            parts.append(value.decode("utf-16-le", "ignore") if isinstance(value, bytes) else str(value))
    for side in (path.with_suffix(".txt"), path.with_suffix(path.suffix + ".txt")):
        if side.exists():
            parts.append(side.read_text(encoding="utf-8", errors="replace").strip())
    colours = _colour_words(img)
    if colours:
        parts.append("colours: " + " ".join(colours))
    meta = {"width": img.width, "height": img.height, "colours": colours}
    return Parsed(_title(path), "image", [Piece(". ".join(p for p in parts if p))], meta, image_path=path)


def _group_segments(segs: list[tuple[float, float, str]], window: float = 30.0) -> list[Piece]:
    pieces: list[Piece] = []
    cur: list[tuple[float, float, str]] = []
    for seg in segs:
        if cur and seg[1] - cur[0][0] > window:
            pieces.append(Piece(" ".join(s[2] for s in cur), start_sec=cur[0][0], end_sec=cur[-1][1]))
            cur = cur[-1:]  # one segment of overlap
        cur.append(seg)
    if cur:
        pieces.append(Piece(" ".join(s[2] for s in cur), start_sec=cur[0][0], end_sec=cur[-1][1]))
    return pieces


def parse_audio(path: Path, transcriber) -> Parsed:
    """`transcriber` may be a zero-arg callable, so whisper only loads when a file needs it."""
    # A sidecar transcript wins (fast, and lets the demo run without whisper):
    # <name>.transcript.json = [[start, end, "text"], ...]
    sidecar = path.with_name(path.stem + ".transcript.json")
    if sidecar.exists():
        segs = [(float(a), float(b), str(t)) for a, b, t in json.loads(sidecar.read_text(encoding="utf-8"))]
        source = "sidecar"
    elif (t := transcriber() if callable(transcriber) else transcriber) is not None:
        segs = t.transcribe(path)
        source = "whisper"
    else:
        raise IngestError("audio needs faster-whisper (not available) or a .transcript.json sidecar")
    pieces = _group_segments(segs)
    duration = segs[-1][1] if segs else 0.0
    return Parsed(_title(path), "audio", pieces, {"transcript_source": source, "duration_sec": duration})


def parse_file(path: Path, *, chunk_size: int, overlap: int, transcriber=None) -> Parsed:
    m = modality_of(path)
    if m == "text":
        return parse_text(path, chunk_size, overlap)
    if m == "pdf":
        return parse_pdf(path, chunk_size, overlap)
    if m == "image":
        return parse_image(path)
    return parse_audio(path, transcriber)
