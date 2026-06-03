"""
Baseline system.
CSCI433/933 Assignment 2 — implements the starter baseline.py scaffold.

Strategy: PROMPT-ONLY generation with NO retrieval.
  The SLM answers using only its trained knowledge — no Shakespeare text
  is retrieved or injected. This establishes a comparison point to show
  how much retrieval improves correctness and grounding.
"""

from __future__ import annotations
from lm_interface import generate_answer
from config import LM_MAX_TOKENS

BASELINE_SYSTEM_PROMPT = """\
You are a helpful assistant with knowledge of Shakespeare's plays:
Hamlet, Macbeth, and Romeo and Juliet.
Answer clearly and helpfully for a beginner who has not read the plays.
Do not invent specific quotes. If unsure, say so honestly.

"""


def baseline_answer(query: str) -> str:
    """
    Produce an answer using only the SLM's built-in knowledge.
    No retrieval. Implements the starter baseline_answer() placeholder.
    """
    prompt = f"{BASELINE_SYSTEM_PROMPT}Question: {query}\n\nAnswer:"
    return generate_answer(prompt, max_tokens=LM_MAX_TOKENS)


if __name__ == "__main__":
    questions = [
        "Who is Hamlet?",
        "Why does Macbeth kill Duncan?",
        "What is the role of Juliet in Romeo and Juliet?",
    ]
    for q in questions:
        print(f"\nQuestion: {q}")
        print("Answer:", baseline_answer(q))
        print("-" * 60)
