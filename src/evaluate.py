"""
Evaluation script.
CSCI433/933 Assignment 2 — extends the provided starter evaluate.py scaffold.

Runs all 15 questions (6 instructor + 9 group-designed) through both
the baseline and RAG systems, then writes a scored CSV template.

Usage:
    python3 src/evaluate.py

Output: results/evaluation_results.csv

Scoring scale (fill in manually after reviewing responses):
    1 = Poor   2 = Weak   3 = Adequate   4 = Good   5 = Excellent
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from config import (
    DEFAULT_TOP_K, EMBEDDING_MODEL_NAME,
    INSTRUCTOR_QUESTIONS_PATH, GROUP_QUESTIONS_PATH,
    EVAL_OUTPUT_PATH, RESULTS_DIR,
)
from data_loader import load_all_plays
from chunking import create_chunks, format_chunk_for_display
from retrieval import EmbeddingRetriever
from baseline import baseline_answer
from rag_chatbot import build_rag_prompt, generate_answer
from lm_interface import generate_answer as lm_generate

Question = Dict[str, Any]

# From starter evaluate.py — fieldnames preserved exactly
FIELDNAMES = [
    "question_id",
    "question",
    "question_type",
    "expected_focus",
    "system",
    "retrieved_passages",
    "generated_response",
    "correctness_score",
    "grounding_score",
    "retrieval_relevance_score",
    "usefulness_score",
    "style_quality_score",
    "comments",
]


def load_questions(path: Path = INSTRUCTOR_QUESTIONS_PATH) -> List[Question]:
    """Load questions from a JSON file. From starter evaluate.py."""
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle both list and {"questions": [...]} formats
    if isinstance(data, list):
        return data
    return data.get("questions", [])


def load_all_questions() -> List[Question]:
    """Load instructor + group-designed questions."""
    questions = load_questions(INSTRUCTOR_QUESTIONS_PATH)
    for q in questions:
        q["source"] = "instructor"

    if GROUP_QUESTIONS_PATH.exists():
        group_qs = load_questions(GROUP_QUESTIONS_PATH)
        for q in group_qs:
            q["source"] = "group"
        questions.extend(group_qs)

    print(f"Loaded {len(questions)} evaluation questions "
          f"({sum(1 for q in questions if q.get('source')=='instructor')} instructor, "
          f"{sum(1 for q in questions if q.get('source')=='group')} group-designed).\n")
    return questions


def run_rag_for_question(
    question: str,
    retriever: EmbeddingRetriever,
    mode: str = "qa",
) -> tuple[str, str]:
    """Run the RAG pipeline for one question."""
    retrieved = retriever.retrieve(question, top_k=DEFAULT_TOP_K)
    prompt    = build_rag_prompt(question, retrieved, mode=mode)
    answer    = lm_generate(prompt)

    evidence_lines = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        evidence_lines.append(
            f"[Rank {rank} | {chunk['play']} Act {chunk['act']} "
            f"Scene {chunk['scene']} | score={score:.4f}]\n"
            + format_chunk_for_display(chunk, max_chars=200)
        )
    return answer, "\n---\n".join(evidence_lines)


def evaluate_all(retriever: EmbeddingRetriever) -> None:
    """Run all questions through both systems and write CSV template."""
    questions = load_all_questions()
    rows: List[Dict[str, Any]] = []

    for q in questions:
        qid   = q.get("id", q.get("question_id", "?"))
        qtext = q.get("question", "")
        qtype = q.get("type", q.get("question_type", "qa"))
        focus = q.get("expected_focus", "")
        mode  = q.get("mode", "qa")

        print(f"\n[{qid}] {qtext[:65]} …")

        # ── Baseline ──────────────────────────────────────────────────────────
        print("  baseline …", end=" ", flush=True)
        try:
            b_answer   = baseline_answer(qtext)
            b_evidence = "N/A — baseline uses no retrieval"
        except Exception as e:
            b_answer, b_evidence = f"ERROR: {e}", "N/A"
        print("done")

        rows.append({
            "question_id": qid, "question": qtext,
            "question_type": qtype, "expected_focus": focus,
            "system": "baseline",
            "retrieved_passages": b_evidence,
            "generated_response": b_answer,
            "correctness_score": "", "grounding_score": "",
            "retrieval_relevance_score": "N/A",
            "usefulness_score": "",
            "style_quality_score": "N/A" if qtype != "stylised" else "",
            "comments": "",
        })

        time.sleep(0.5)

        # ── RAG ───────────────────────────────────────────────────────────────
        print("  rag      …", end=" ", flush=True)
        try:
            r_answer, r_evidence = run_rag_for_question(qtext, retriever, mode=mode)
        except Exception as e:
            r_answer, r_evidence = f"ERROR: {e}", "N/A"
        print("done")

        rows.append({
            "question_id": qid, "question": qtext,
            "question_type": qtype, "expected_focus": focus,
            "system": "rag",
            "retrieved_passages": r_evidence,
            "generated_response": r_answer,
            "correctness_score": "", "grounding_score": "",
            "retrieval_relevance_score": "",
            "usefulness_score": "",
            "style_quality_score": "N/A" if qtype != "stylised" else "",
            "comments": "",
        })

        time.sleep(0.5)

    # Write CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with EVAL_OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nEvaluation CSV written to: {EVAL_OUTPUT_PATH}")
    print("Fill in the score columns after reviewing each response.")


def main() -> None:
    print("=" * 60)
    print("Evaluation — Baseline vs. RAG")
    print("=" * 60 + "\n")

    records   = load_all_plays()
    chunks    = create_chunks(records)
    retriever = EmbeddingRetriever(EMBEDDING_MODEL_NAME)
    retriever.build_index(chunks)

    evaluate_all(retriever)


if __name__ == "__main__":
    main()
