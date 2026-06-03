"""
Language model interface — microsoft/phi-2 via HuggingFace Transformers.

No API key required. Runs entirely on CPU.
First run downloads ~6 GB to ~/.cache/huggingface/ (once only).
Subsequent runs load from cache in ~30 seconds.

Design:
  Model is loaded once and cached in memory (_model, _tokenizer).
  This means the first call takes ~30s but all subsequent calls are fast.
"""

from __future__ import annotations
from config import LM_MODEL_NAME, LM_MAX_TOKENS

_model     = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        raise ImportError(
            "torch and transformers are required.\n"
            "Run: pip install -r requirements.txt"
        )

    print(f"\nLoading SLM: {LM_MODEL_NAME}")
    print("(First run: downloads ~6 GB. Subsequent runs load from cache.)\n")

    _tokenizer = AutoTokenizer.from_pretrained(
        LM_MODEL_NAME, trust_remote_code=True
    )
    _model = AutoModelForCausalLM.from_pretrained(
        LM_MODEL_NAME,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    _model.eval()
    print("SLM loaded successfully.\n")
    return _model, _tokenizer


def generate_answer(prompt: str, max_tokens: int = LM_MAX_TOKENS) -> str:
    """
    Generate a response from the local SLM.
    This is the function called by rag_chatbot.py and baseline.py.
    """
    import torch

    model, tokenizer = _load_model()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
