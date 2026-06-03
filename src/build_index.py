"""
Build and test a simple retrieval index.
CSCI433/933 Assignment 2 — built on the provided starter build_index.py.

Run this once before using the chatbot or evaluation:
    python src/build_index.py

Embeddings are cached to data/processed/embeddings_cache.npz.
Subsequent runs load from cache instantly (no recomputation needed).
"""

from config import DEFAULT_TOP_K, EMBEDDING_MODEL_NAME
from data_loader import load_all_plays
from chunking import create_chunks, format_chunk_for_display
from retrieval import EmbeddingRetriever


def main() -> None:
    print("=" * 60)
    print("Building Shakespeare RAG Index")
    print("=" * 60 + "\n")

    # Load scenes from all three plays
    records = load_all_plays()
    chunks  = create_chunks(records)
    print(f"Created {len(chunks)} retrieval chunks.\n")

    # Build / load embedding index
    retriever = EmbeddingRetriever(EMBEDDING_MODEL_NAME)
    retriever.build_index(chunks)

    # Sanity check — same test query as starter
    query = "Why does Macbeth kill Duncan?"
    results = retriever.retrieve(query, top_k=DEFAULT_TOP_K)

    print("Query:", query)
    print("\nTop retrieved chunks:\n")
    for rank, (chunk, score) in enumerate(results, start=1):
        print("=" * 80)
        print(f"Rank {rank} | Score: {score:.4f}")
        print(format_chunk_for_display(chunk))

    print("\nIndex ready. Run rag_chatbot.py to start the chatbot.")


if __name__ == "__main__":
    main()
