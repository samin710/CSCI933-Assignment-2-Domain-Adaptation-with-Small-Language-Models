"""
Shakespeare RAG Web Application.
CSCI433/933 Assignment 2

A Flask web server that serves the chatbot UI and handles all RAG logic.

Usage:
    pip3 install flask
    python3 src/app.py

Then open your browser at: http://localhost:8080
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

from flask import Flask, request, jsonify, send_from_directory

# Add src to path so imports work
sys.path.insert(0, str(Path(__file__).parent))

from config import DEFAULT_TOP_K, EMBEDDING_MODEL_NAME
from data_loader import load_all_plays
from chunking import create_chunks, format_chunk_for_display
from retrieval import EmbeddingRetriever
from lm_interface import generate_answer
from config import LM_MAX_TOKENS, STYLE_MAX_TOKENS, PROMPT_DIR

app = Flask(__name__, static_folder=str(Path(__file__).parents[1] / "ui"))

# ── Global retriever (loaded once at startup) ─────────────────────────────
retriever: EmbeddingRetriever = None
chunks_global: List[Dict[str, Any]] = []

MODE_INSTRUCTIONS = {
    "explain": (
        "Explain clearly for a complete beginner who has never read Shakespeare. "
        "Use the retrieved evidence. Avoid jargon. Keep it plain and accessible."
    ),
    "qa": (
        "Answer the factual question accurately using the retrieved passages. "
        "Cite which play, act, and scene your answer draws from."
    ),
    "evidence": (
        "Summarise what each retrieved passage shows. "
        "State which passage is most directly relevant to the question."
    ),
    "stylised": (
        "Write a SHORT creative response in Shakespearean style under 150 words. "
        "Begin with: [Creative output — not textual evidence]\n"
        "Then add a plain-English summary of what it means."
    ),
}


def build_prompt(query: str, retrieved: List[Tuple], mode: str) -> str:
    system = (PROMPT_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    mode_instr = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["qa"])

    blocks = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        blocks.append(
            f"[Context {rank} | {chunk['play']}, Act {chunk['act']}, "
            f"Scene {chunk['scene']} | score={score:.4f}]\n"
            f"Summary: {chunk.get('scene_summary','')}\n\n"
            f"{chunk.get('raw_text', chunk.get('text',''))[:600]}"
        )

    return (
        f"{system}\n\n"
        f"Instruction: {mode_instr}\n\n"
        f"Retrieved context:\n" + "\n\n---\n\n".join(blocks) +
        f"\n\nQuestion: {query}\n\nAnswer:"
    )


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the chatbot UI."""
    return send_from_directory(
        str(Path(__file__).parents[1] / "ui"), "shakespeare_chatbot.html"
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Main RAG endpoint.
    Receives: { query, mode }
    Returns:  { answer, evidence: [{play, act, scene, summary, keywords, score}] }
    """
    global retriever

    data  = request.get_json(force=True)
    query = data.get("query", "").strip()
    mode  = data.get("mode", "qa")

    if not query:
        return jsonify({"error": "No query provided"}), 400

    # Retrieve relevant scene chunks
    retrieved = retriever.retrieve(query, top_k=DEFAULT_TOP_K)

    # Format evidence for the frontend
    evidence = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        evidence.append({
            "rank":     rank,
            "play":     chunk.get("play", ""),
            "act":      chunk.get("act", ""),
            "scene":    chunk.get("scene", ""),
            "location": chunk.get("location", ""),
            "summary":  chunk.get("scene_summary", ""),
            "keywords": chunk.get("keywords", []),
            "excerpt":  chunk.get("raw_text", "")[:400],
            "score":    round(score, 4),
        })

    # Build prompt and generate answer
    prompt  = build_prompt(query, retrieved, mode)
    max_tok = STYLE_MAX_TOKENS if mode == "stylised" else LM_MAX_TOKENS

    try:
        answer = generate_answer(prompt, max_tokens=max_tok)
    except Exception as e:
        answer = f"Error generating answer: {str(e)}"

    return jsonify({"answer": answer, "evidence": evidence})


@app.route("/api/status")
def status():
    """Health check endpoint."""
    return jsonify({
        "status":  "ready",
        "chunks":  len(chunks_global),
        "model":   "microsoft/phi-2",
        "embedding": EMBEDDING_MODEL_NAME,
    })


# ── Startup ───────────────────────────────────────────────────────────────

def initialise():
    global retriever, chunks_global

    print("\n" + "=" * 60)
    print("  Shakespeare RAG Web Server")
    print("  CSCI433/933 Assignment 2")
    print("=" * 60)

    print("\nLoading dataset …")
    records       = load_all_plays()
    chunks_global = create_chunks(records)
    print(f"Created {len(chunks_global)} chunks.\n")

    print("Building retrieval index …")
    retriever = EmbeddingRetriever(EMBEDDING_MODEL_NAME)
    retriever.build_index(chunks_global)

    print("\n" + "─" * 60)
    print("  Server ready!")
    print("  Open your browser at:  http://localhost:8080")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    initialise()
    app.run(host="0.0.0.0", port=8080, debug=False)