#!/usr/bin/env python
"""Create a tiny randomly-initialised chat model (Qwen2 architecture, ChatML template)
for CPU-only pipeline tests - no download needed.

    python scripts/make_tiny_model.py --out tiny_model
    python scripts/06_finetune.py --config configs/smoke.yaml --model tiny_model \
        --data data_smoke/dolly/human_24.jsonl --run_id tiny__human__s42 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CHATML = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tiny_model")
    ap.add_argument("--corpus", nargs="*", default=None, help="text/jsonl files to train the BPE tokenizer on")
    ap.add_argument("--vocab_size", type=int, default=2048)
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    texts = []
    for p in args.corpus or []:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                texts.append(" ".join(str(v) for v in d.values() if isinstance(v, str)))
            except json.JSONDecodeError:
                texts.append(line)
    if not texts:
        texts = ["Instruction: write something. Input: <noinput> Output: hello world, this is a tiny corpus."] * 50
        texts += [f"Example {i}: the quick brown fox jumps over the lazy dog number {i}." for i in range(500)]

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<pad>"]
    tok = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, special_tokens=specials)
    tok.train_from_iterator(texts, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<pad>",
                                   bos_token=None, unk_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|endoftext|>"])
    fast.chat_template = CHATML
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(out)

    cfg = Qwen2Config(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id,
                      bos_token_id=None)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)
    model.generation_config.eos_token_id = fast.eos_token_id
    model.generation_config.pad_token_id = fast.pad_token_id
    model.save_pretrained(out)
    n = sum(p.numel() for p in model.parameters())
    print(f"tiny model with {n/1e6:.2f}M params and {len(fast)} tokens saved to {out}")


if __name__ == "__main__":
    main()
