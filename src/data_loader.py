"""
Data loading utilities.
CSCI433/933 Assignment 2 — built on the provided starter data_loader.py.

The provided dataset has this structure:
    { "metadata": {...}, "scenes": [ {scene_record}, ... ] }

Each scene record contains:
    play, act, scene, scene_id, location, text,
    scene_summary, keywords, utterances

This loader extracts scene-level records and enriches each scene with
a combined embedding_text (summary + keywords + text) for richer retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from config import PLAY_FILES

Record = Dict[str, Any]


def _extract_records(obj: Any) -> List[Record]:
    """
    Extract a list of records from a JSON object.
    Handles list, or dict with common keys (scenes, records, utterances, etc.)
    Preserved from starter data_loader.py.
    """
    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        for key in ["records", "utterances", "scenes", "chunks", "data"]:
            if key in obj and isinstance(obj[key], list):
                return obj[key]

    raise ValueError(
        "Could not extract records. Expected a list or a dictionary containing "
        "one of: records, utterances, scenes, chunks, data."
    )


def load_json_records(path: Path) -> List[Record]:
    """
    Load one processed Shakespeare JSON file.
    Preserved from starter data_loader.py.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find dataset file: {path}\n"
            "Place the provided dataset files in data/processed/."
        )

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    return _extract_records(obj)


def load_all_plays() -> List[Record]:
    """
    Load scene records from all three compulsory plays.
    Preserved from starter data_loader.py — extended to add embedding_text.

    Each scene record is enriched with an 'embedding_text' field that
    concatenates scene_summary + keywords + text for richer embeddings.
    """
    all_records: List[Record] = []

    for play_key, path in PLAY_FILES.items():
        records = load_json_records(path)
        for r in records:
            r.setdefault("play_key", play_key)
            # Enrich with combined embedding text
            summary  = r.get("scene_summary", "")
            keywords = ", ".join(r.get("keywords", []))
            text     = r.get("text", "")
            r["embedding_text"] = f"{summary}\nKeywords: {keywords}\n\n{text}".strip()
        all_records.extend(records)
        print(f"  Loaded {len(records):>3} scenes  [{play_key}]")

    print(f"  Total: {len(all_records)} scene records across all three plays.\n")
    return all_records


if __name__ == "__main__":
    records = load_all_plays()
    print(f"Loaded {len(records)} records.")
    print("First record keys:", list(records[0].keys()))
