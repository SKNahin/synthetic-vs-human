#!/usr/bin/env python
"""Step 1 - Prepare data (proposal Sec. 4).

* Download Dolly-15K and normalise it to {instruction, input, output, category}.
* Select N_SEED seed examples (stratified by category, short enough to be used
  as in-context demonstrations).
* Sample a disjoint, size-matched human-written training set (N_HUMAN) whose
  category distribution matches Dolly, plus a spare pool used to replace
  contaminated examples in Ablation 1.
* Download IFEval (541 prompts) in the official ``input_data.jsonl`` format.

Outputs (under <data_dir>):
  dolly/dolly_all.jsonl, dolly/seeds.jsonl, dolly/human_<N>.jsonl,
  dolly/human_spare.jsonl, dolly/category_distribution.json,
  ifeval/input_data.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import (Timer, get_logger, mark_done, read_jsonl, write_json,  # noqa: E402
                                 write_jsonl)

log = get_logger("01_prepare_data")

IFEVAL_GITHUB_RAW = ("https://raw.githubusercontent.com/google-research/google-research/master/"
                     "instruction_following_eval/data/input_data.jsonl")


def n_words(ex) -> int:
    return len(ex["instruction"].split()) + len((ex.get("input") or "").split()) + len(ex["output"].split())


def allocate(total: int, weights: dict, minimum: int = 0) -> dict:
    """Largest-remainder allocation of `total` across categories proportional to weights."""
    keys = list(weights)
    s = float(sum(weights.values()))
    raw = {k: total * weights[k] / s for k in keys}
    alloc = {k: max(minimum, int(raw[k])) for k in keys}
    diff = total - sum(alloc.values())
    order = sorted(keys, key=lambda k: raw[k] - int(raw[k]), reverse=True)
    i = 0
    while diff != 0 and keys:
        k = order[i % len(order)]
        if diff > 0:
            alloc[k] += 1
            diff -= 1
        elif alloc[k] > minimum:
            alloc[k] -= 1
            diff += 1
        i += 1
        if i > 10 * len(order) + abs(diff) + 10:
            break
    return alloc


def load_dolly(cfg, local: str | None):
    if local:
        log.info(f"Loading Dolly from local file {local}")
        rows = read_jsonl(local)
    else:
        from datasets import load_dataset
        log.info(f"Downloading {cfg.data['dolly_id']} from the Hugging Face Hub ...")
        ds = load_dataset(cfg.data["dolly_id"], split="train")
        rows = [dict(r) for r in ds]
    out, seen = [], set()
    for i, r in enumerate(rows):
        inst = (r.get("instruction") or "").strip()
        resp = (r.get("response") or r.get("output") or "").strip()
        ctx = (r.get("context") or r.get("input") or "").strip()
        cat = (r.get("category") or "unknown").strip()
        if not inst or not resp:
            continue
        key = " ".join(inst.lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": r.get("id") or f"dolly-{i:05d}", "instruction": inst, "input": ctx,
                    "output": resp, "category": cat, "source": "dolly"})
    log.info(f"Dolly: {len(rows)} rows -> {len(out)} after dropping empty / duplicate instructions")
    return out


def load_ifeval(cfg, local: str | None):
    rows = None
    if local:
        log.info(f"Loading IFEval from local file {local}")
        rows = read_jsonl(local)
    else:
        try:
            from datasets import load_dataset
            log.info(f"Downloading {cfg.data['ifeval_id']} from the Hugging Face Hub ...")
            ds = load_dataset(cfg.data["ifeval_id"], split="train")
            rows = [dict(r) for r in ds]
        except Exception as e:
            log.warning(f"HF download failed ({e!r}); falling back to GitHub raw copy")
            with urllib.request.urlopen(IFEVAL_GITHUB_RAW, timeout=60) as r:
                rows = [json.loads(l) for l in r.read().decode("utf-8").splitlines() if l.strip()]
    norm = []
    for r in rows:
        kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]
        norm.append({"key": int(r["key"]), "prompt": r["prompt"],
                     "instruction_id_list": list(r["instruction_id_list"]), "kwargs": kws})
    norm.sort(key=lambda r: r["key"])
    log.info(f"IFEval: {len(norm)} prompts")
    return norm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dolly_local", default=None, help="jsonl with Dolly-format rows (offline use)")
    ap.add_argument("--ifeval_local", default=None, help="jsonl with IFEval rows (offline use)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    done = cfg.dolly_dir / ".done"
    if done.exists() and not args.force:
        log.info(f"Already done ({done}); use --force to redo.")
        return
    t = Timer()
    rng = random.Random(cfg.seed)
    d = cfg.data
    n_seed, n_human = int(d["n_seed"]), int(d["n_human"])
    n_spare = max(1, int(round(n_human * float(d.get("spare_frac", 0.15)))))
    min_seeds = int(d.get("min_seeds_per_category", 8))
    max_demo_words = int(d.get("max_demo_words", 250))

    dolly = load_dolly(cfg, args.dolly_local)
    write_jsonl(cfg.dolly_dir / "dolly_all.jsonl", dolly)

    by_cat = collections.defaultdict(list)
    for ex in dolly:
        by_cat[ex["category"]].append(ex)
    cats = sorted(by_cat)
    dolly_counts = {c: len(by_cat[c]) for c in cats}
    log.info("Dolly category counts: " + json.dumps(dolly_counts))

    need = n_seed + n_human + n_spare
    if need > len(dolly):
        raise SystemExit(f"Need {need} Dolly examples but only {len(dolly)} available")

    # ---- seeds: stratified, short examples only (eligible as in-context demos)
    seed_alloc = allocate(n_seed, dolly_counts, minimum=min_seeds)
    seeds = []
    for c in cats:
        pool = [ex for ex in by_cat[c] if n_words(ex) <= max_demo_words]
        rng.shuffle(pool)
        if len(pool) < seed_alloc[c]:
            log.warning(f"category {c}: only {len(pool)} short examples for {seed_alloc[c]} seeds; "
                        f"relaxing length limit")
            extra = [ex for ex in by_cat[c] if ex not in pool]
            rng.shuffle(extra)
            pool += extra
        seeds += pool[: seed_alloc[c]]
    seed_ids = {ex["id"] for ex in seeds}

    # ---- human training set + spare pool: stratified over the remaining examples
    remaining = {c: [ex for ex in by_cat[c] if ex["id"] not in seed_ids] for c in cats}
    for c in cats:
        rng.shuffle(remaining[c])
    human_alloc = allocate(n_human, dolly_counts)
    spare_alloc = allocate(n_spare, dolly_counts)
    human, spare = [], []
    for c in cats:
        pool = remaining[c]
        h, s = human_alloc[c], spare_alloc[c]
        if len(pool) < h + s:
            raise SystemExit(f"category {c}: need {h + s} but only {len(pool)} remain")
        human += pool[:h]
        spare += pool[h:h + s]
    rng.shuffle(human)
    rng.shuffle(spare)

    for ex in seeds:
        ex["role"] = "seed"
    for ex in human:
        ex["role"] = "human_train"
    for ex in spare:
        ex["role"] = "human_spare"

    write_jsonl(cfg.seeds_path, seeds)
    write_jsonl(cfg.human_path, human)
    write_jsonl(cfg.human_spare_path, spare)

    human_counts = collections.Counter(ex["category"] for ex in human)
    dist = {
        "dolly_total": len(dolly),
        "dolly_counts": dolly_counts,
        "seed_counts": dict(collections.Counter(ex["category"] for ex in seeds)),
        "human_counts": dict(human_counts),
        "human_fractions": {c: human_counts[c] / len(human) for c in cats},
        "spare_counts": dict(collections.Counter(ex["category"] for ex in spare)),
        "n_seed": len(seeds), "n_human": len(human), "n_spare": len(spare),
        "max_demo_words": max_demo_words, "seed": cfg.seed,
    }
    write_json(cfg.dolly_dir / "category_distribution.json", dist)
    log.info(f"seeds={len(seeds)} human={len(human)} spare={len(spare)}")
    log.info("human category counts: " + json.dumps(dict(human_counts)))

    # ---- IFEval
    ifeval = load_ifeval(cfg, args.ifeval_local)
    write_jsonl(cfg.ifeval_path, ifeval)

    mark_done(done, {"n_seed": len(seeds), "n_human": len(human), "n_spare": len(spare),
                     "n_ifeval": len(ifeval), "elapsed_s": t.elapsed()})
    log.info(f"Step 1 finished in {t}. Files in {cfg.data_dir}")


if __name__ == "__main__":
    main()
