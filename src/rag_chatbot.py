"""
Shakespeare-Aware RAG Chatbot.
CSCI433/933 Assignment 2 — implements the starter rag_chatbot.py scaffold.

Preserves all starter functions:
  load_system_prompt(), build_rag_prompt(), generate_answer(), main()

Extended with:
  - Four interaction modes: explain | qa | evidence | stylised
  - Mode-specific prompt instructions
  - Evidence displayed before every answer

Usage:
    python src/rag_chatbot.py

Commands:
    mode explain    — beginner-friendly explanations
    mode qa         — factual question answering (default)
    mode evidence   — show and summarise retrieved passages
    mode stylised   — Shakespearean style response (<=150 words)
    quit            — exit
"""

from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Tuple

from config import DEFAULT_TOP_K, EMBEDDING_MODEL_NAME, PROMPT_DIR, STYLE_MAX_TOKENS, LM_MAX_TOKENS
from data_loader import load_all_plays
from chunking import create_chunks, format_chunk_for_display
from retrieval import EmbeddingRetriever
from lm_interface import generate_answer

Chunk = Dict[str, Any]

# ── Mode instructions ─────────────────────────────────────────────────────────
MODE_INSTRUCTIONS: Dict[str, str] = {
    "explain": (
        "The user wants a clear explanation for a complete beginner who has "
        "never read Shakespeare. Use the retrieved evidence. Avoid jargon. "
        "Keep explanations plain, warm, and accessible."
    ),
    "qa": (
        "The user is asking a factual question about the play. "
        "Answer accurately using the retrieved passages as your primary source. "
        "Cite which play, act, and scene your answer draws from."
    ),
    "evidence": (
        "The user wants to see the source passages. "
        "Briefly summarise what each retrieved passage shows, "
        "then state which one is most directly relevant to the question."
    ),
    "stylised": (
        "Write a SHORT creative response in Shakespearean style (under 150 words). "
        "Begin your response with: [Creative output — not textual evidence]\n"
        "After the stylised response, provide a plain-English summary of what it means."
    ),
}


def load_system_prompt() -> str:
    """Load the system prompt from prompts/system_prompt.txt. From starter."""
    prompt_path = PROMPT_DIR / "system_prompt.txt"
    return prompt_path.read_text(encoding="utf-8")


def build_rag_prompt(
    query: str,
    retrieved: List[Tuple[Chunk, float]],
    mode: str = "qa",
) -> str:
    """
    Build a prompt for a RAG-based answer.
    Extended from starter build_rag_prompt() to include mode instructions.
    """
    system_prompt    = load_system_prompt()
    mode_instruction = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["qa"])

    context_blocks = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Context {rank} | {chunk['play']}, Act {chunk['act']}, "
            f"Scene {chunk['scene']} | similarity={score:.4f}]\n"
            f"{format_chunk_for_display(chunk)}"
        )

    context = "\n\n".join(context_blocks)

    prompt = (
        f"{system_prompt}\n\n"
        f"Instruction: {mode_instruction}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"User question:\n{query}\n\n"
        f"Answer:\n"
    )
    return prompt


def main() -> None:
    """Main chatbot loop. Extended from starter main()."""
    print("\nLoading dataset …")
    records = load_all_plays()
    chunks  = create_chunks(records)

    retriever = EmbeddingRetriever(EMBEDDING_MODEL_NAME)
    retriever.build_index(chunks)

    print("\n" + "═" * 60)
    print("  Shakespeare-Aware RAG Chatbot  (Phi-2 SLM — local)")
    print("  Plays: Hamlet · Macbeth · Romeo & Juliet")
    print("═" * 60)
    print("Modes:    explain | qa | evidence | stylised")
    print("Commands: mode <name>  |  quit")
    print("Note:     First question loads the SLM (~30 sec). Subsequent")
    print("          questions are faster as the model stays in memory.")
    print("─" * 60 + "\n")

    current_mode = "qa"

    while True:
        try:
            raw = input(f"[{current_mode}] Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue
        if raw.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break
        if raw.lower().startswith("mode "):
            requested = raw.split(maxsplit=1)[1].strip().lower()
            if requested in MODE_INSTRUCTIONS:
                current_mode = requested
                print(f"  Mode set to: {current_mode}\n")
            else:
                print(f"  Unknown mode. Choose from: {list(MODE_INSTRUCTIONS)}\n")
            continue

        # ── Retrieve ──────────────────────────────────────────────────────────
        retrieved = retriever.retrieve(raw, top_k=DEFAULT_TOP_K)

        # ── Display evidence (always shown) ───────────────────────────────────
        print("\nRetrieved evidence:")
        for rank, (chunk, score) in enumerate(retrieved, start=1):
            print("-" * 80)
            print(f"Rank {rank} | Score: {score:.4f}")
            print(format_chunk_for_display(chunk))

        # ── Build prompt ──────────────────────────────────────────────────────
        prompt = build_rag_prompt(raw, retrieved, mode=current_mode)

        # ── Generate answer ───────────────────────────────────────────────────
        max_tok = STYLE_MAX_TOKENS if current_mode == "stylised" else LM_MAX_TOKENS
        print(f"\nGenerating answer (mode: {current_mode}) …\n")
        answer = generate_answer(prompt, max_tokens=max_tok)

        print("Generated answer:")
        print(textwrap.fill(answer, width=72))
        print("\n")


if __name__ == "__main__":
    main()
