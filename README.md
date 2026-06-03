# Assignment 2 — Shakespeare-Aware SLM/RAG System

## CSCI433/933 — Machine Learning Algorithms and Applications

---

## Overview

This project implements a Shakespeare-aware RAG chatbot using:

- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2` (CPU, 80 MB)
- **Retrieval**: cosine similarity over 73 scene-level chunks (sklearn)
- **Language model**: `microsoft/phi-2` (local SLM, 2.7B params, no API key)
- **Dataset**: Hamlet, Macbeth, Romeo and Juliet (73 scenes, 3613 utterances)

---

## Quick Start

### 1. Install dependencies

```bash
pip3 install -r requirements.txt
```

### 2. Build the index (run once)

```bash
python3 src/build_index.py
```

### 3. Run the CLI chatbot

```bash
python3 src/rag_chatbot.py
```

### 4. Run the UI chatbot

```
pip3 install flask
python3 src/app.py
```

### 5. Run evaluation

```bash
python3 src/evaluate.py
```

---

## Interaction Modes

| Mode     | Command         | Description                      |
| -------- | --------------- | -------------------------------- |
| Q&A      | `mode qa`       | Factual questions (default)      |
| Explain  | `mode explain`  | Beginner-friendly explanations   |
| Evidence | `mode evidence` | Show retrieved source passages   |
| Stylised | `mode stylised` | Shakespearean style (≤150 words) |

---

## Project Structure

```
assignment2_project/
├── data/
│   ├── processed/   — hamlet.json, macbeth.json, romeo_and_juliet.json
│   └── raw/         — scene_chunks.jsonl, utterances.jsonl files
├── src/
│   ├── config.py         — paths, model names
│   ├── data_loader.py    — loads scenes from JSON
│   ├── chunking.py       — scene-level chunking strategy
│   ├── retrieval.py      — EmbeddingRetriever with caching
│   ├── build_index.py    — builds/caches embedding index
│   ├── lm_interface.py   — local Phi-2 SLM interface
│   ├── baseline.py       — prompt-only baseline (no retrieval)
│   ├── rag_chatbot.py    — full RAG pipeline CLI
│   └── evaluate.py       — evaluation runner
├── prompts/
│   └── system_prompt.txt
├── results/
│   ├── instructor_questions.json
│   ├── group_questions.json
│   └── evaluation_results.csv  (generated)
├── ui/
│   └── shakespeare_chatbot.html
├── requirements.txt
└── README.md
```
