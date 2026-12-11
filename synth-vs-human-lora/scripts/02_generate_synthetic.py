#!/usr/bin/env python
"""Step 2 - two-stage synthetic instruction/answer generation (proposal Sec. 3).

For ONE generator model (``--generator <key>``):
  * pick a target category (quotas match the category distribution of the
    human-written training set),
  * build a compact prompt from human seed *instructions* in that category,
  * sample and validate a new instruction plus optional input,
  * generate an answer only for each accepted instruction in a second batch,
  * drop malformed / truncated outputs, apply the heuristic filter, and drop
    instructions whose ROUGE-L with any existing instruction exceeds 0.7,
  * repeat (batched through vLLM) until N_SYNTHETIC + spare valid examples exist.

Outputs (under <data_dir>/synthetic/<generator>/):
  synthetic_<N>.jsonl   the N valid examples used for fine-tuning
  spare.jsonl           extra valid examples (replacement pool for Ablation 1)
  raw_generations.jsonl every raw model output with its parse/filter outcome
  stats.json            acceptance / rejection statistics per round
"""
from __future__ import annotations

import argparse
import collections
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.generation import make_backend  # noqa: E402
from synthhuman.io_utils import (Timer, append_jsonl, get_logger, mark_done, read_json,  # noqa: E402
                                 read_jsonl, write_json, write_jsonl)
from synthhuman.prompts import (build_answer_messages, build_instruction_messages,  # noqa: E402
                                parse_instruction_generation)
from synthhuman.text_filters import RougeLDeduper, heuristic_reject_reason  # noqa: E402

log = get_logger("02_generate")


def allocate(total: int, weights: dict) -> dict:
    keys = list(weights)
    s = float(sum(weights.values()))
    raw = {k: total * weights[k] / s for k in keys}
    alloc = {k: int(raw[k]) for k in keys}
    for k in sorted(keys, key=lambda k: raw[k] - int(raw[k]), reverse=True):
        if sum(alloc.values()) >= total:
            break
        alloc[k] += 1
    return alloc


def n_words(ex) -> int:
    return len(ex["instruction"].split()) + len((ex.get("input") or "").split()) + len(ex["output"].split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--generator", required=True, help="model key from the config (e.g. qwen3b)")
    ap.add_argument("--backend", default=None, help="vllm | hf (overrides config)")
    ap.add_argument("--model_path", default=None, help="override the HF id / local path of the generator")
    ap.add_argument("--dedup_against_human", action="store_true",
                    help="also reject instructions similar to the human-written training set")
    ap.add_argument("--allow_partial", action="store_true", help="do not fail if quotas are not met")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    gen_key = args.generator
    spec = cfg.models[gen_key]
    model_path = args.model_path or spec.hf_id
    g = cfg.generation
    backend_name = args.backend or g.get("backend", "vllm")

    out_dir = cfg.synthetic_dir(gen_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / ".done"
    if done.exists() and not args.force:
        log.info(f"Already done ({done}); use --force to redo.")
        return
    timer = Timer()

    # ------------------------------------------------------------------ data
    seeds = read_jsonl(cfg.seeds_path)
    dist = read_json(cfg.dolly_dir / "category_distribution.json")
    human_counts = dist["human_counts"]
    cats = sorted(human_counts)
    n_target = int(cfg.data["n_synthetic"])
    n_spare = max(1, int(round(n_target * float(cfg.data.get("spare_frac", 0.15)))))
    target_q = allocate(n_target, human_counts)
    spare_q = allocate(n_spare, human_counts)
    need = {c: target_q[c] + spare_q[c] for c in cats}
    log.info(f"generator={gen_key} ({model_path}); quotas (train+spare): {need}")

    seeds_by_cat = collections.defaultdict(list)
    for ex in seeds:
        seeds_by_cat[ex["category"]].append(ex)
    for c in cats:
        if not seeds_by_cat[c]:
            raise SystemExit(f"no seed examples for category {c}")

    k_demos = int(g.get("demos_per_prompt", 8))
    thr = float(g.get("rouge_threshold", 0.7))
    min_words, max_words = int(g.get("min_words", 4)), int(g.get("max_words", 150))

    deduper = RougeLDeduper(threshold=thr)
    deduper.add_many(ex["instruction"] for ex in seeds)
    if args.dedup_against_human:
        deduper.add_many(ex["instruction"] for ex in read_jsonl(cfg.human_path))

    # ------------------------------------------------------------------ resume
    accepted_path = out_dir / "accepted_all.jsonl"
    stats_path = out_dir / "stats.json"
    accepted_by_cat = collections.defaultdict(list)
    mode = "two_stage_instruction_then_answer_v1"
    stats = {"generator": gen_key, "model": model_path, "generation_mode": mode,
             "rounds": [], "totals": collections.Counter()}
    if accepted_path.exists() and not args.force:
        for ex in read_jsonl(accepted_path):
            accepted_by_cat[ex["category"]].append(ex)
            deduper.add(ex["instruction"])
        if stats_path.exists():
            prev = read_json(stats_path)
            if prev.get("generation_mode") != mode:
                raise SystemExit(
                    "Existing accepted examples were generated with a different protocol. "
                    "Re-run with --force to regenerate a consistent synthetic dataset."
                )
            stats["rounds"] = prev.get("rounds", [])
            stats["totals"] = collections.Counter(prev.get("totals", {}))
        log.info(f"Resuming with {sum(len(v) for v in accepted_by_cat.values())} accepted examples")
    elif args.force:
        for p in (accepted_path, out_dir / "raw_generations.jsonl", stats_path):
            if p.exists():
                p.unlink()
    n_acc = sum(len(v) for v in accepted_by_cat.values())

    # ------------------------------------------------------------------ engine
    backend_kwargs = dict(seed=cfg.seed, max_model_len=int(g.get("max_model_len", 8192)))
    if backend_name == "vllm":
        backend_kwargs.update(tensor_parallel_size=int(g.get("tensor_parallel_size", 1)),
                              gpu_memory_utilization=float(g.get("gpu_memory_utilization", 0.9)),
                              dtype=g.get("dtype", "auto"))
    else:
        backend_kwargs.update(batch_size=int(g.get("hf_batch_size", 8)))
    backend = make_backend(backend_name, model_path, **backend_kwargs)

    rng = random.Random(cfg.seed * 1000 + sum(map(ord, gen_key)))
    batch_cap = int(g.get("batch_size", 512))
    overshoot = float(g.get("overshoot", 1.6))
    max_rounds = int(g.get("max_rounds", 80))
    round_idx = len(stats["rounds"])

    def remaining():
        return {c: max(0, need[c] - len(accepted_by_cat[c])) for c in cats}

    while round_idx < max_rounds:
        rem = remaining()
        todo = {c: r for c, r in rem.items() if r > 0}
        if not todo:
            break
        # how many prompts per category this round
        want = {c: max(1, math.ceil(r * overshoot)) for c, r in todo.items()}
        tot = sum(want.values())
        if tot > batch_cap:
            scale = batch_cap / tot
            want = {c: max(1, int(w * scale)) for c, w in want.items()}
        prompts, meta = [], []
        for c, n in want.items():
            seed_pool = seeds_by_cat[c]
            for _ in range(n):
                demos = rng.sample(seed_pool, min(k_demos, len(seed_pool)))
                prompts.append(build_instruction_messages(demos, c))
                meta.append({"category": c, "demo_ids": [d["id"] for d in demos]})
        t_round = time.time()
        outs = backend.chat_generate(prompts, temperature=float(g.get("temperature", 0.7)),
                                     top_p=float(g.get("top_p", 0.95)),
                                     max_tokens=int(g.get("instruction_max_new_tokens", 256)),
                                     seed=cfg.seed + 7919 * round_idx)
        counts, detail = collections.Counter(), collections.Counter()
        raw_rows, new_rows, candidates = [], [], []
        # A round-local deduper prevents two independently sampled prompts in this
        # batch from accepting near-identical instructions before either has an answer.
        round_deduper = RougeLDeduper(threshold=thr)
        round_deduper.add_many(ex["instruction"] for ex in seeds)
        round_deduper.add_many(ex["instruction"] for rows in accepted_by_cat.values() for ex in rows)
        if args.dedup_against_human:
            round_deduper.add_many(ex["instruction"] for ex in read_jsonl(cfg.human_path))
        for m, o in zip(meta, outs):
            c = m["category"]
            row = {"round": round_idx, "category": c, "demo_ids": m["demo_ids"], "finish_reason": o.finish_reason,
                   "instruction_raw": o.text, "status": None}
            parsed = parse_instruction_generation(o.text) if o.finish_reason == "stop" else None
            if o.finish_reason != "stop":
                row["status"] = f"rejected:{o.finish_reason}"
            elif parsed is None:
                row["status"] = "rejected:malformed"
            else:
                reason = heuristic_reject_reason(parsed["instruction"], min_words=min_words, max_words=max_words)
                if reason:
                    row["status"] = f"rejected:heuristic:{reason}"
                else:
                    dup, sim, match = round_deduper.is_duplicate(parsed["instruction"])
                    row["max_rouge_l"] = round(sim, 4)
                    if dup:
                        row["status"] = "rejected:rouge_l"
                        row["most_similar"] = match
                    elif len(accepted_by_cat[c]) >= need[c]:
                        row["status"] = "rejected:category_full"
                    else:
                        round_deduper.add(parsed["instruction"])
                        row["status"] = "pending_answer"
                        candidates.append((row, parsed, c, sim))
            raw_rows.append(row)
        # Answers are generated only for valid, non-duplicate instructions.
        if candidates:
            answer_prompts = [build_answer_messages(p["instruction"], p["input"], c)
                              for _, p, c, _ in candidates]
            answer_outs = backend.chat_generate(
                answer_prompts, temperature=float(g.get("temperature", 0.7)), top_p=float(g.get("top_p", 0.95)),
                max_tokens=int(g.get("answer_max_new_tokens", g.get("max_new_tokens", 1024))),
                seed=cfg.seed + 7919 * round_idx + 1,
            )
            for (row, parsed, c, sim), answer in zip(candidates, answer_outs):
                row["answer_finish_reason"] = answer.finish_reason
                row["answer_raw"] = answer.text
                if answer.finish_reason != "stop":
                    row["status"] = f"rejected:answer_{answer.finish_reason}"
                elif not answer.text.strip():
                    row["status"] = "rejected:empty_answer"
                elif len(accepted_by_cat[c]) >= need[c]:
                    row["status"] = "rejected:category_full"
                else:
                    n_acc += 1
                    ex = {"id": f"syn-{gen_key}-{n_acc:05d}", "instruction": parsed["instruction"],
                          "input": parsed["input"], "output": answer.text.strip(), "category": c,
                          "source": f"synthetic:{gen_key}", "generator": gen_key, "generator_model": model_path,
                          "generation_mode": mode, "round": round_idx, "demo_ids": row["demo_ids"],
                          "max_rouge_l_at_accept": round(sim, 4)}
                    accepted_by_cat[c].append(ex)
                    deduper.add(ex["instruction"])
                    new_rows.append(ex)
                    row["status"] = "accepted"
        for row in raw_rows:
            parts = row["status"].split(":")
            counts[":".join(parts[:2])] += 1
            detail[row["status"]] += 1
        append_jsonl(out_dir / "raw_generations.jsonl", raw_rows)
        append_jsonl(accepted_path, new_rows)
        stats["totals"].update(counts)
        stats["totals"].update({"detail/" + k: v for k, v in detail.items()})
        rstat = {"round": round_idx, "n_prompts": len(prompts), "elapsed_s": round(time.time() - t_round, 1),
                 "accepted_total": n_acc, "counts": dict(counts), "detail": dict(detail), "remaining": remaining()}
        stats["rounds"].append(rstat)
        write_json(stats_path, {**stats, "totals": dict(stats["totals"])})
        acc_rate = counts.get("accepted", 0) / max(1, len(prompts))
        log.info(f"[{gen_key}] round {round_idx}: {len(prompts)} prompts -> {counts.get('accepted', 0)} accepted "
                 f"({acc_rate:.0%}); total {n_acc}/{sum(need.values())}; "
                 f"rejections: " + ", ".join(f"{k.split(':',1)[1]}={v}" for k, v in sorted(counts.items())
                                               if k.startswith("rejected:")))
        round_idx += 1

    rem = remaining()
    if any(rem.values()):
        msg = f"quota not met after {round_idx} rounds: remaining {rem}"
        if not args.allow_partial:
            raise SystemExit(msg + " (increase generation.max_rounds or pass --allow_partial)")
        log.warning(msg)

    # ------------------------------------------------------------------ split train / spare
    train, spare = [], []
    for c in cats:
        rows = accepted_by_cat[c]
        train += rows[: target_q[c]]
        spare += rows[target_q[c]: need[c]]
    rng2 = random.Random(cfg.seed)
    rng2.shuffle(train)
    for ex in train:
        ex["role"] = "synthetic_train"
    for ex in spare:
        ex["role"] = "synthetic_spare"
    write_jsonl(cfg.synthetic_path(gen_key), train)
    write_jsonl(cfg.synthetic_spare_path(gen_key), spare)
    summary = {
        "generator": gen_key, "model": model_path, "backend": backend_name,
        "n_train": len(train), "n_spare": len(spare), "rounds": round_idx,
        "train_category_counts": dict(collections.Counter(ex["category"] for ex in train)),
        "totals": dict(stats["totals"]), "elapsed_s": timer.elapsed(),
        "rouge_full_computations": deduper.n_full_computations, "rouge_bound_skips": deduper.n_bound_skips,
        "avg_output_words": sum(len(ex["output"].split()) for ex in train) / max(1, len(train)),
        "avg_instruction_words": sum(len(ex["instruction"].split()) for ex in train) / max(1, len(train)),
        "frac_with_input": sum(1 for ex in train if ex["input"]) / max(1, len(train)),
    }
    write_json(out_dir / "summary.json", summary)
    mark_done(done, summary)
    backend.close()
    log.info(f"[{gen_key}] wrote {len(train)} train + {len(spare)} spare examples in {timer}")


if __name__ == "__main__":
    main()
