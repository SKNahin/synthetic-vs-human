#!/usr/bin/env python
"""Step 7 - IFEval evaluation of one model (proposal Sec. 5).

Generates a greedy response for every IFEval prompt with vLLM (the model's chat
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
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.generation import make_backend  # noqa: E402
from synthhuman.ifeval_scoring import load_ifeval, load_registry, score_responses  # noqa: E402
from synthhuman.io_utils import Timer, get_logger, read_jsonl, write_json, write_jsonl  # noqa: E402

log = get_logger("07_eval")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="HF id or local checkpoint directory")
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--backend", default=None, help="vllm | hf (overrides config)")
    ap.add_argument("--n_prompts", type=int, default=None, help="evaluate only the first N prompts")
    ap.add_argument("--meta", default="", help="extra 'k=v,k=v' metadata stored in the result json")
    ap.add_argument("--responses", default=None,
                    help="score an existing responses jsonl ({key, response}) instead of generating")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ev = cfg.evaluation
    out_json = cfg.eval_dir / f"{args.run_id}.json"
    if out_json.exists() and not args.force:
        log.info(f"[{args.run_id}] eval result exists ({out_json}); skipping")
        return
    timer = Timer()
    load_registry()  # fail early if the checker code is missing
    n_prompts = args.n_prompts if args.n_prompts is not None else ev.get("n_prompts")
    examples = load_ifeval(cfg.ifeval_path, n_prompts)
    log.info(f"[{args.run_id}] {len(examples)} IFEval prompts; model={args.model}")

    if args.responses:
        responses = {int(r["key"]): r["response"] for r in read_jsonl(args.responses)}
        gen_time, backend_name = 0.0, "precomputed"
    else:
        backend_name = args.backend or ev.get("backend", "vllm")
        kw = dict(seed=cfg.seed, max_model_len=int(ev.get("max_model_len", 4096)))
        if backend_name == "vllm":
            kw.update(tensor_parallel_size=int(ev.get("tensor_parallel_size", 1)),
                      gpu_memory_utilization=float(ev.get("gpu_memory_utilization", 0.9)),
                      dtype=ev.get("dtype", "bfloat16"))
        else:
            kw.update(batch_size=int(ev.get("hf_batch_size", 8)))
        backend = make_backend(backend_name, args.model, **kw)
        convs = [[{"role": "user", "content": ex.prompt}] for ex in examples]
        t0 = time.time()
        outs = backend.chat_generate(convs, temperature=0.0, top_p=1.0, max_tokens=int(ev.get("max_new_tokens", 1280)))
        gen_time = time.time() - t0
        responses = {ex.key: o.text for ex, o in zip(examples, outs)}
        n_len = sum(1 for o in outs if o.finish_reason == "length")
        log.info(f"[{args.run_id}] generated {len(outs)} responses in {gen_time/60:.1f} min "
                 f"({n_len} hit the length limit)")
        write_jsonl(cfg.eval_dir / f"{args.run_id}.responses.jsonl",
                    [{"key": ex.key, "prompt": ex.prompt, "response": o.text, "finish_reason": o.finish_reason}
                     for ex, o in zip(examples, outs)])
        backend.close()

    scored = score_responses(examples, responses)
    meta = {}
    for kv in filter(None, args.meta.split(",")):
        k, _, v = kv.partition("=")
        meta[k.strip()] = v.strip()
    result = {
        "run_id": args.run_id, "model": args.model, "n_prompts": len(examples), "backend": backend_name,
        "metrics": scored["metrics"], "tier0_strict": scored["tier0_strict"], "tier0_loose": scored["tier0_loose"],
        "tier1_strict": scored["tier1_strict"], "evaluator": scored["evaluator"], "meta": meta,
        "generation_time_s": gen_time, "total_time_s": timer.elapsed(),
        "max_new_tokens": ev.get("max_new_tokens", 1280), "decoding": "greedy",
        "per_example": scored["per_example"],
    }
    write_json(out_json, result)
    m = scored["metrics"]
    log.info(f"[{args.run_id}] prompt_strict={m['prompt_strict']:.4f} inst_strict={m['inst_strict']:.4f} "
             f"prompt_loose={m['prompt_loose']:.4f} inst_loose={m['inst_loose']:.4f}  ({timer}) -> {out_json}")


if __name__ == "__main__":
    main()
