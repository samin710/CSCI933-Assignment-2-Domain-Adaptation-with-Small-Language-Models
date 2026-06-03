"""
Embedding and retrieval utilities.
CSCI433/933 Assignment 2 — built on the provided starter retrieval.py.

The starter used sklearn cosine_similarity. This implementation preserves
the same EmbeddingRetriever class and interface, adds embedding caching
to disk so embeddings are not recomputed on every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import CACHE_PATH

Chunk = Dict[str, Any]


class EmbeddingRetriever:
    """
    Simple embedding-based retriever.
    Preserved from starter retrieval.py — extended with disk caching.
    """

    def __init__(self, embedding_model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            ) from exc

        print(f"Loading embedding model: {embedding_model_name}")
        self.model = SentenceTransformer(embedding_model_name)
        self.chunks: List[Chunk]          = []
        self.embeddings: Optional[np.ndarray] = None

    def build_index(
        self,
        chunks: List[Chunk],
        cache_path: Path = CACHE_PATH,
        force_rebuild: bool = False,
    ) -> None:
        """
        Create embeddings for all chunks.
        Extended from starter: adds caching to avoid recomputation.
        """
        if not chunks:
            raise ValueError("No chunks supplied to build_index().")

        self.chunks = chunks

        if not force_rebuild and cache_path.exists():
            print(f"Loading cached embeddings from {cache_path.name} …")
            data = np.load(cache_path, allow_pickle=True)
            self.embeddings = data["embeddings"]
            print(f"  {len(self.embeddings)} embeddings loaded from cache.\n")
            return

        print(f"Computing embeddings for {len(chunks)} chunks …")
        texts = [chunk["text"] for chunk in chunks]
        self.embeddings = np.asarray(
            self.model.encode(texts, show_progress_bar=True, batch_size=16)
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, embeddings=self.embeddings)
        print(f"  Embeddings saved to cache: {cache_path.name}\n")

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        """
        Retrieve top-k chunks for a query.
        Preserved from starter retrieval.py (sklearn cosine_similarity).
        """
        if self.embeddings is None:
            raise RuntimeError("Index has not been built. Call build_index() first.")

        query_embedding = np.asarray(self.model.encode([query]))
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]
