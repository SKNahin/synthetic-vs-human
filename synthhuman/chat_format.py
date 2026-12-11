"""Chat-template tokenisation for SFT with loss only on the assistant turn."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .prompts import build_sft_messages


def dtype_kwargs(torch_dtype) -> Dict[str, object]:
    """`dtype=` for transformers >= 4.56 (5.x warns on `torch_dtype`), `torch_dtype=` before."""
    try:
        from packaging.version import Version
        import transformers
        new = Version(transformers.__version__) >= Version("4.56.0")
    except Exception:  # pragma: no cover
        new = False
    return {"dtype": torch_dtype} if new else {"torch_dtype": torch_dtype}


def _ids(tokenizer, messages, add_generation_prompt: bool) -> List[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    if isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


def tokenize_example(tokenizer, ex: Dict, max_len: int) -> Optional[Dict[str, List[int]]]:
    """Return {'input_ids','attention_mask','labels'} or None if the prompt alone exceeds max_len.

    labels = -100 on the prompt (system + user + assistant header) tokens, so the
    loss is computed only on the assistant response (+ end-of-turn token).
    """
    messages = build_sft_messages(ex)
    prompt_ids = _ids(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _ids(tokenizer, messages, add_generation_prompt=False)
    # Prefix check: the generation prompt should be a prefix of the full conversation.
    n_p = len(prompt_ids)
    if full_ids[:n_p] != prompt_ids:
        # Fall back to the longest common prefix (template quirks, e.g. trailing newline handling)
        n_p = 0
        for a, b in zip(prompt_ids, full_ids):
            if a != b:
                break
            n_p += 1
    if n_p >= max_len or n_p >= len(full_ids):
        return None
    input_ids = full_ids[:max_len]
    labels = [-100] * n_p + input_ids[n_p:]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels,
            "n_prompt_tokens": n_p, "truncated": int(len(full_ids) > max_len)}


def template_sanity_check(tokenizer) -> Tuple[bool, str]:
    """Verify that the chat template masks cleanly on a toy example."""
    ex = {"instruction": "Say hello.", "input": "", "output": "Hello!"}
    r = tokenize_example(tokenizer, ex, 512)
    if r is None:
        return False, "toy example could not be tokenized"
    resp = tokenizer.decode([t for t in r["labels"] if t != -100])
    ok = "hello" in resp.lower() and "say hello" not in resp.lower()  # response supervised, prompt masked
    return ok, f"supervised text = {resp!r}"
