#!/usr/bin/env python
"""Step 7 - IFEval evaluation of one model (proposal Sec. 5).

Samples `evaluation.n_trials` responses (T=`sampling_temperature`, top-p=`sampling_top_p`) per IFEval prompt with vLLM (the model's chat
template is applied, max 1280 new tokens as in lm-eval-harness) and scores the
responses with the public IFEval checkers:
  strict / loose x prompt-level / instruction-level accuracy.

Example:
  python scripts/07_eval_ifeval.py --config configs/full.yaml \
      --model runs/qwen3b__human__s42/model --run_id qwen3b__human__s42
  python scripts/07_eval_ifeval.py --config configs/full.yaml \
      --model Qwen/Qwen2.5-3B-Instruct --run_id qwen3b__base   # un-tuned baseline

Output: <results_dir>/eval/<run_id>.json   (+ <run_id>.responses.jsonl)
"""
from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.generation import make_backend  # noqa: E402
from synthhuman.ifeval_scoring import load_ifeval, load_registry, score_responses  # noqa: E402
from synthhuman.io_utils import Timer, get_logger, read_json, read_jsonl, write_json, write_jsonl  # noqa: E402
from synthhuman.squad_eval import evaluate_squad_with_backend  # noqa: E402

log = get_logger("07_eval")


def merge_lora_for_vllm(base_model: str, adapter: str, output_dir: Path) -> Path:
    """Materialize a disposable merged model so vLLM never executes LoRA ops.

    vLLM 0.12's LoRA Triton kernel does not compile on the B200 software
    stack.  A merged PEFT model is mathematically the same model for inference
    but uses vLLM's normal, fast kernels.  The caller deletes this directory
    immediately after evaluation, retaining only the final adapter.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output_dir.exists():
        shutil.rmtree(output_dir)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    log.info("Merging LoRA adapter temporarily for vLLM evaluation: %s", output_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(output_dir)
    del merged, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="HF id or local checkpoint directory")
    ap.add_argument("--lora_adapter", default=None, help="final LoRA adapter directory; --model is the base-model ID")
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--backend", default=None, help="vllm | hf (overrides config)")
    ap.add_argument("--n_prompts", type=int, default=None, help="evaluate only the first N prompts")
    ap.add_argument("--meta", default="", help="extra 'k=v,k=v' metadata stored in the result json")
    ap.add_argument("--responses", default=None,
                    help="score an existing responses jsonl ({key, response}) instead of generating")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--also_squad", action="store_true", help="evaluate SQuAD with this same loaded backend")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg.evaluation
    out_json = cfg.eval_dir / f"{args.run_id}.json"
    n_trials = int(ev.get("n_trials", 3))
    temperature = float(ev.get("sampling_temperature", 0.7))
    top_p = float(ev.get("sampling_top_p", 0.95))
    protocol = {"n_trials": n_trials, "temperature": temperature, "top_p": top_p}
    if out_json.exists() and not args.force:
        prior = read_json(out_json)
        if prior.get("evaluation_protocol") == protocol:
            log.info(f"[{args.run_id}] matching repeated-sampling result exists ({out_json}); skipping")
            return
        log.info(f"[{args.run_id}] prior result uses a different evaluation protocol; regenerating")
    timer = Timer()
    load_registry()  # fail early if the checker code is missing
    n_prompts = args.n_prompts if args.n_prompts is not None else ev.get("n_prompts")
    examples = load_ifeval(cfg.ifeval_path, n_prompts)
    log.info(f"[{args.run_id}] {len(examples)} IFEval prompts; model={args.model}")

    if args.responses:
        responses = {int(r["key"]): r["response"] for r in read_jsonl(args.responses)}
        gen_time, backend_name = 0.0, "precomputed"
        trial_scores = [score_responses(examples, responses)]
    else:
        backend_name = args.backend or ev.get("backend", "vllm")
        merged_dir = None
        eval_model = args.model
        eval_adapter = args.lora_adapter
        # Avoid vLLM's unsupported B200 LoRA Triton path.  This temporary full
        # model exists only while vLLM evaluates it and is always removed.
        if args.lora_adapter and backend_name == "vllm":
            merged_dir = cfg.runs_dir / args.run_id / ".merged_for_vllm_eval"
            eval_model = str(merge_lora_for_vllm(args.model, args.lora_adapter, merged_dir))
            eval_adapter = None
        kw = dict(seed=cfg.seed, max_model_len=int(ev.get("max_model_len", 4096)))
        if backend_name == "vllm":
            visible_gpus = int(os.environ.get("AVAILABLE_GPU_COUNT", "1"))
            # The full configuration targets a two-B200 allocation.  Cap at
            # what the scheduler exposed; a one-GPU job remains valid.
            tensor_parallel = min(2, max(1, visible_gpus))
            kw.update(tensor_parallel_size=tensor_parallel,
                      gpu_memory_utilization=float(ev.get("gpu_memory_utilization", 0.9)),
                      dtype=ev.get("dtype", "bfloat16"))
        else:
            kw.update(batch_size=int(ev.get("hf_batch_size", 8)))
        backend = None
        try:
            backend = make_backend(backend_name, eval_model, lora_adapter=eval_adapter, **kw)
            convs = [[{"role": "user", "content": ex.prompt}] for ex in examples]
            trial_scores, gen_time = [], 0.0
            for trial in range(n_trials):
                t0 = time.time()
                outs = backend.chat_generate(convs, temperature=temperature, top_p=top_p,
                                             max_tokens=int(ev.get("max_new_tokens", 1280)), seed=cfg.seed + trial)
                gen_time += time.time() - t0
                responses = {ex.key: o.text for ex, o in zip(examples, outs)}
                trial_scores.append(score_responses(examples, responses))
                n_len = sum(1 for o in outs if o.finish_reason == "length")
                log.info(f"[{args.run_id}] trial {trial + 1}/{n_trials}: {len(outs)} responses "
                         f"({n_len} hit the length limit)")
                write_jsonl(cfg.eval_dir / f"{args.run_id}.trial{trial + 1}.responses.jsonl",
                            [{"key": ex.key, "prompt": ex.prompt, "response": o.text, "finish_reason": o.finish_reason}
                             for ex, o in zip(examples, outs)])
            if args.also_squad:
                evaluate_squad_with_backend(cfg, args.run_id, backend, n_trials=n_trials,
                                            temperature=temperature, top_p=top_p, seed=cfg.seed)
        finally:
            if backend is not None:
                backend.close()
            if merged_dir is not None and merged_dir.exists():
                shutil.rmtree(merged_dir)
                log.info("Removed temporary merged evaluation model: %s", merged_dir)

    scored = trial_scores[0]
    metric_names = trial_scores[0]["metrics"].keys()
    scored["metrics"] = {m: statistics.mean(s["metrics"][m] for s in trial_scores) for m in metric_names}
    metric_std = {m: statistics.stdev(s["metrics"][m] for s in trial_scores) if len(trial_scores) > 1 else 0.0
                  for m in metric_names}
    meta = {}
    for kv in filter(None, args.meta.split(",")):
        k, _, v = kv.partition("=")
        meta[k.strip()] = v.strip()
    result = {
        "run_id": args.run_id, "model": args.model, "lora_adapter": args.lora_adapter,
        "n_prompts": len(examples), "backend": backend_name,
        "metrics": scored["metrics"], "metrics_std": metric_std, "trials": trial_scores,
        "evaluation_protocol": protocol, "tier0_strict": scored["tier0_strict"], "tier0_loose": scored["tier0_loose"],
        "tier1_strict": scored["tier1_strict"], "evaluator": scored["evaluator"], "meta": meta,
        "generation_time_s": gen_time, "total_time_s": timer.elapsed(),
        "max_new_tokens": ev.get("max_new_tokens", 1280), "decoding": f"sampling(T={temperature}, top_p={top_p}) x {n_trials} trials",
        "per_example": scored["per_example"],
    }
    write_json(out_json, result)
    m = scored["metrics"]
    log.info(f"[{args.run_id}] prompt_strict={m['prompt_strict']:.4f} inst_strict={m['inst_strict']:.4f} "
             f"prompt_loose={m['prompt_loose']:.4f} inst_loose={m['inst_loose']:.4f}  ({timer}) -> {out_json}")


if __name__ == "__main__":
    main()
