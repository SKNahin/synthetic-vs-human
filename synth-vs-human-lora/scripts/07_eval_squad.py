#!/usr/bin/env python
"""Evaluate one base model or LoRA adapter on a fixed SQuAD v2 validation subset.

Only answerable validation examples are used.  Exact Match and token F1 are
computed with the official SQuAD normalization convention, making this a
deterministic complement to IFEval's instruction-constraint checks.
"""
from __future__ import annotations

import argparse
import collections
import re
import shutil
import statistics
import string
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.generation import make_backend  # noqa: E402
from synthhuman.io_utils import Timer, get_logger, read_json, write_json, write_jsonl  # noqa: E402

log = get_logger("07_squad")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: list[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(answer) for answer in answers))


def f1_score(prediction: str, answers: list[str]) -> float:
    pred = normalize_answer(prediction).split()
    if not pred:
        return float(any(not normalize_answer(answer) for answer in answers))
    best = 0.0
    for answer in answers:
        gold = normalize_answer(answer).split()
        common = collections.Counter(pred) & collections.Counter(gold)
        n_common = sum(common.values())
        if n_common:
            precision, recall = n_common / len(pred), n_common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def merge_lora_for_vllm(base_model: str, adapter: str, output_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output_dir.exists():
        shutil.rmtree(output_dir)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    log.info("Merging LoRA adapter temporarily for vLLM SQuAD evaluation: %s", output_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(output_dir)
    del merged, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora_adapter", default=None)
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--backend", default=None, choices=["vllm", "hf"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg, ev = load_config(args.config), load_config(args.config).evaluation
    out_json = cfg.squad_dir / f"{args.run_id}.json"
    n_trials = int(ev.get("n_trials", 3))
    temperature = float(ev.get("sampling_temperature", 0.7))
    top_p = float(ev.get("sampling_top_p", 0.95))
    protocol = {"n_trials": n_trials, "temperature": temperature, "top_p": top_p}
    if out_json.exists() and not args.force:
        if read_json(out_json).get("evaluation_protocol") == protocol:
            log.info("[%s] matching repeated-sampling SQuAD result exists (%s); skipping", args.run_id, out_json)
            return
        log.info("[%s] prior SQuAD result uses a different evaluation protocol; regenerating", args.run_id)
    from datasets import load_dataset

    n_examples = int(ev.get("squad_n_examples", 1000))
    sample_seed = int(ev.get("squad_seed", 2027))
    ds = load_dataset(cfg.data.get("squad_v2_id", "rajpurkar/squad_v2"), split="validation")
    rows = [dict(r) for r in ds if r["answers"]["text"]]
    rows = list(__import__("random").Random(sample_seed).sample(rows, min(n_examples, len(rows))))
    log.info("[%s] SQuAD v2: %d fixed answerable validation examples", args.run_id, len(rows))

    backend_name = args.backend or ev.get("backend", "vllm")
    merged_dir, eval_model, eval_adapter = None, args.model, args.lora_adapter
    if args.lora_adapter and backend_name == "vllm":
        merged_dir = cfg.runs_dir / args.run_id / ".merged_for_vllm_squad"
        eval_model, eval_adapter = str(merge_lora_for_vllm(args.model, args.lora_adapter, merged_dir)), None
    kw = dict(seed=cfg.seed, max_model_len=int(ev.get("squad_max_model_len", 4096)))
    if backend_name == "vllm":
        import os
        kw.update(tensor_parallel_size=min(2, max(1, int(os.environ.get("AVAILABLE_GPU_COUNT", "1")))),
                  gpu_memory_utilization=float(ev.get("gpu_memory_utilization", 0.9)), dtype=ev.get("dtype", "bfloat16"))
    else:
        kw.update(batch_size=int(ev.get("hf_batch_size", 16)))
    conversations = [[{"role": "user", "content":
                      f"Answer the question using only the provided context. Give only a short answer.\n\nContext: {r['context']}\n\nQuestion: {r['question']}\n\nAnswer:"}]
                     for r in rows]
    timer, backend = Timer(), None
    try:
        backend = make_backend(backend_name, eval_model, lora_adapter=eval_adapter, **kw)
        trial_metrics = []
        for trial in range(n_trials):
            outs = backend.chat_generate(conversations, temperature=temperature, top_p=top_p,
                                         max_tokens=int(ev.get("squad_max_new_tokens", 32)), seed=cfg.seed + trial)
            em = [exact_match(o.text, r["answers"]["text"]) for r, o in zip(rows, outs)]
            f1 = [f1_score(o.text, r["answers"]["text"]) for r, o in zip(rows, outs)]
            trial_metrics.append({"exact_match": sum(em) / len(em), "f1": sum(f1) / len(f1)})
            cfg.squad_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(cfg.squad_dir / f"{args.run_id}.trial{trial + 1}.responses.jsonl", [
                {"id": r["id"], "question": r["question"], "prediction": o.text,
                 "answers": r["answers"]["text"], "exact_match": x, "f1": y}
                for r, o, x, y in zip(rows, outs, em, f1)
            ])
            log.info("[%s] SQuAD trial %d/%d: EM=%.4f F1=%.4f", args.run_id, trial + 1, n_trials,
                     trial_metrics[-1]["exact_match"], trial_metrics[-1]["f1"])
    finally:
        if backend is not None:
            backend.close()
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir)
            log.info("Removed temporary merged SQuAD model: %s", merged_dir)
    cfg.squad_dir.mkdir(parents=True, exist_ok=True)
    means = {k: statistics.mean(m[k] for m in trial_metrics) for k in ("exact_match", "f1")}
    stds = {k: statistics.stdev(m[k] for m in trial_metrics) if len(trial_metrics) > 1 else 0.0
            for k in ("exact_match", "f1")}
    write_json(out_json, {"run_id": args.run_id, "model": args.model, "lora_adapter": args.lora_adapter,
                          "dataset": "rajpurkar/squad_v2", "split": "validation", "answerable_only": True,
                          "n_examples": len(rows), "sample_seed": sample_seed, "backend": backend_name,
                          "metrics": means, "metrics_std": stds, "trials": trial_metrics,
                          "evaluation_protocol": protocol,
                          "generation_time_s": timer.elapsed()})
    log.info("[%s] SQuAD mean EM=%.4f±%.4f F1=%.4f±%.4f -> %s", args.run_id, means["exact_match"],
             stds["exact_match"], means["f1"], stds["f1"], out_json)


if __name__ == "__main__":
    main()
