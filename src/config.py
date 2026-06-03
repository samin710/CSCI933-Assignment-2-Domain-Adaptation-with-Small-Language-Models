"""
Configuration for the Assignment 2 starter code.
CSCI433/933 - Machine Learning Algorithms and Applications

Built directly on the provided starter config.py.
Students should adjust these values to match their own implementation.

Language model: microsoft/phi-2 (local SLM, no API key required)
  - 2.7B parameters, runs on CPU, no internet after first download
  - First run downloads ~6 GB to ~/.cache/huggingface/ (once only)
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR     = PROJECT_ROOT / "data" / "processed"
PROMPT_DIR   = PROJECT_ROOT / "prompts"
RESULTS_DIR  = PROJECT_ROOT / "results"

# ── Dataset files (from starter) ─────────────────────────────────────────────
PLAY_FILES = {
    "hamlet":           DATA_DIR / "hamlet.json",
    "macbeth":          DATA_DIR / "macbeth.json",
    "romeo_and_juliet": DATA_DIR / "romeo_and_juliet.json",
}

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 3

# ── Embedding model (from starter) ───────────────────────────────────────────
# sentence-transformers/all-MiniLM-L6-v2:
#   80 MB, CPU-only, Apache 2.0 licence, no API key required.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ── Small Language Model ──────────────────────────────────────────────────────
# microsoft/phi-2: 2.7B-parameter SLM, runs on CPU, no API key needed.
# Assignment justification: Phi-2 is Microsoft's Small Language Model
# designed for efficient resource-constrained deployment — exactly what
# the assignment requires as a locally deployable SLM.
LM_MODEL_NAME    = "microsoft/phi-2"
LM_MAX_TOKENS    = 300
STYLE_MAX_TOKENS = 180

# ── Embedding cache ───────────────────────────────────────────────────────────
CACHE_PATH = DATA_DIR / "embeddings_cache.npz"

# ── Evaluation ────────────────────────────────────────────────────────────────
INSTRUCTOR_QUESTIONS_PATH = RESULTS_DIR / "instructor_questions.json"
GROUP_QUESTIONS_PATH      = RESULTS_DIR / "group_questions.json"
EVAL_OUTPUT_PATH          = RESULTS_DIR / "evaluation_results.csv"
