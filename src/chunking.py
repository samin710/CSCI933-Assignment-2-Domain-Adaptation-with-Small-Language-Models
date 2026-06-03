"""
Chunking utilities.
CSCI433/933 Assignment 2 — built on the provided starter chunking.py.

Chunking strategy chosen: ENHANCED SCENE-LEVEL CHUNKING
─────────────────────────────────────────────────────────
Each retrieval unit = one complete scene (73 total across three plays).

Justification:
  • A scene is Shakespeare's natural dramatic unit: one location, one time,
    one cluster of events. Scene-level chunks retain full conversational
    context that utterance-level or fixed-size splits would destroy.
  • 73 chunks is small enough that cosine similarity over all of them
    runs in < 1 ms on laptop CPU; FAISS would add complexity with no benefit.
  • The embedding_text field (summary + keywords + scene text) gives the
    embedding model both thematic and linguistic signals, improving retrieval.

Students may extend this with utterance-level or overlapping chunks.
"""

from __future__ import annotations

from typing import Any, Dict, List

Record = Dict[str, Any]
Chunk  = Dict[str, Any]


def _get_text(record: Record) -> str:
    """
    Extract text from a record using common field names.
    Preserved from starter chunking.py — extended to prefer embedding_text.
    """
    # Use pre-built enriched text if available
    enriched = record.get("embedding_text", "")
    if enriched:
        return enriched

    # Starter fallback: try common field names
    for key in ["text", "utterance", "excerpt", "content", "passage"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    # Last resort: combine summary fields
    parts = []
    for key in ["speaker", "summary", "modern_summary"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return " ".join(parts).strip()


def create_chunks(records: List[Record]) -> List[Chunk]:
    """
    Convert structured scene records into retrieval chunks.
    Built on starter create_chunks() — preserves all field names,
    adds scene_summary and keywords for display and scoring.
    """
    chunks: List[Chunk] = []

    for i, record in enumerate(records):
        text = _get_text(record)
        if not text:
            continue

        chunk: Chunk = {
            # Fields from starter
            "chunk_id": (
                record.get("scene_id")
                or record.get("source_id")
                or record.get("id")
                or f"chunk_{i:06d}"
            ),
            "play":    record.get("play",    record.get("play_key", "unknown")),
            "act":     record.get("act",     None),
            "scene":   record.get("scene",   None),
            "speaker": record.get("speaker", None),
            "text":    text,
            "metadata": record,
            # Extra fields for display and evaluation
            "scene_summary": record.get("scene_summary", ""),
            "keywords":      record.get("keywords",      []),
            "location":      record.get("location",      ""),
            "raw_text":      record.get("text",          ""),  # original scene prose
        }
        chunks.append(chunk)

    return chunks


def format_chunk_for_display(chunk: Chunk, max_chars: int = 500) -> str:
    """
    Format a retrieved chunk for display to the user.
    Extended from starter format_chunk_for_display() to include summary.
    """
    play    = chunk.get("play",    "Unknown play")
    act     = chunk.get("act",     "?")
    scene   = chunk.get("scene",   "?")
    speaker = chunk.get("speaker", "")
    summary = chunk.get("scene_summary", "")
    loc     = chunk.get("location", "")

    header = f"{play}, Act {act}, Scene {scene}"
    if loc:
        header += f" — {loc}"
    if speaker:
        header += f", Speaker: {speaker}"

    lines = [f"[{header}]"]
    if summary:
        lines.append(f"Summary: {summary}")

    raw = chunk.get("raw_text", chunk.get("text", ""))
    if raw:
        excerpt = raw[:max_chars]
        if len(raw) > max_chars:
            excerpt += " …"
        lines.append(excerpt)

    return "\n".join(lines)
