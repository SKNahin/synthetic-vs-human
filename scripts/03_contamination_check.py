#!/usr/bin/env python
"""Step 3 - Contamination check against IFEval (proposal Ablation 1).

A training example is flagged as *contaminated* if its instruction (or
instruction + input) ...
  * exactly matches an IFEval prompt after normalisation, or
  * has ROUGE-L F1 >= `contamination.rouge_threshold` (0.7) with an IFEval prompt, or
  * shares any `contamination.ngram`-gram (13-gram, GPT-3 style) with an IFEval prompt.

For every training dataset (human + each synthetic set) we write a *clean*
version in which flagged examples are replaced by clean examples from the
corresponding spare pool (same category when possible), keeping the size fixed.

Outputs:
  <data_dir>/clean/human-clean.jsonl, <data_dir>/clean/syn-<gen>-clean.jsonl
  <results_dir>/contamination/report.json  (+ report.csv, flagged_examples.jsonl)
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import (Timer, get_logger, mark_done, read_jsonl, write_json,  # noqa: E402
                                 write_jsonl)
from synthhuman.text_filters import (RougeLDeduper, normalize_for_exact,  # noqa: E402
                                     word_ngrams)

log = get_logger("03_contamination")


class IFEvalMatcher:
    def __init__(self, prompts, rouge_threshold: float, ngram: int):
        self.prompts = prompts
        self.exact = {normalize_for_exact(p): i for i, p in enumerate(prompts)}
        self.dedup = RougeLDeduper(threshold=rouge_threshold)
        self.dedup.add_many(prompts)
        self.ngram = ngram
        self.ngram_index = collections.defaultdict(set)
        for i, p in enumerate(prompts):
            for ng in word_ngrams(p, ngram):
                self.ngram_index[ng].add(i)

    def check(self, text: str):
        """Return (flag_kind | None, matched_prompt_idx | None, max_rouge)."""
        key = normalize_for_exact(text)
        if key in self.exact:
            return "exact", self.exact[key], 1.0
        for ng in word_ngrams(text, self.ngram):
            if ng in self.ngram_index:
                return f"{self.ngram}-gram", next(iter(self.ngram_index[ng])), None
        dup, sim, match = self.dedup.is_duplicate(text)
        if sim >= self.dedup.threshold:
            idx = self.prompts.index(match) if match in self.prompts else None
            return "rouge_l", idx, sim
        return None, None, sim


def flag_dataset(rows, matcher):
    flagged = []
    for ex in rows:
        inst = ex["instruction"]
        full = inst + ("\n" + ex["input"] if ex.get("input") else "")
        for field, text in (("instruction", inst), ("instruction+input", full)):
            kind, idx, sim = matcher.check(text)
            if kind:
                flagged.append({"id": ex["id"], "kind": kind, "field": field, "max_rouge_l": sim,
                                "ifeval_key_index": idx, "instruction": inst[:300]})
                break
    return flagged


def clean_dataset(rows, flagged_ids, spare_rows, spare_flagged_ids, rng_seed: int):
    import random
    rng = random.Random(rng_seed)
    spare_by_cat = collections.defaultdict(list)
    for ex in spare_rows:
        if ex["id"] not in spare_flagged_ids:
            spare_by_cat[ex["category"]].append(ex)
    for c in spare_by_cat:
        rng.shuffle(spare_by_cat[c])
    out, replaced, unfilled = [], [], 0
    for ex in rows:
        if ex["id"] not in flagged_ids:
            out.append(ex)
            continue
        pool = spare_by_cat.get(ex["category"]) or next((v for v in spare_by_cat.values() if v), None)
        if pool:
            rep = dict(pool.pop())
            rep["role"] = "replacement_for:" + ex["id"]
            out.append(rep)
            replaced.append((ex["id"], rep["id"]))
        else:
            unfilled += 1
    return out, replaced, unfilled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = cfg.results_dir / "contamination"
    done = out_dir / ".done"
    if done.exists() and not args.force:
        log.info(f"Already done ({done}); use --force to redo.")
        return
    t = Timer()
    cc = cfg.contamination
    ifeval = read_jsonl(cfg.ifeval_path)
    prompts = [r["prompt"] for r in ifeval]
    matcher = IFEvalMatcher(prompts, float(cc.get("rouge_threshold", 0.7)), int(cc.get("ngram", 13)))

    datasets = {"human": (cfg.human_path, cfg.human_spare_path)}
    for gk in cfg.generators:
        datasets[f"syn-{gk}"] = (cfg.synthetic_path(gk), cfg.synthetic_spare_path(gk))

    report, all_flagged = {}, []
    for key, (train_p, spare_p) in datasets.items():
        if not train_p.exists():
            log.warning(f"{key}: {train_p} missing, skipping")
            continue
        rows = read_jsonl(train_p)
        spare = read_jsonl(spare_p) if spare_p.exists() else []
        fl = flag_dataset(rows, matcher)
        fl_spare = flag_dataset(spare, matcher)
        clean, replaced, unfilled = clean_dataset(rows, {f["id"] for f in fl}, spare, {f["id"] for f in fl_spare},
                                                  cfg.seed)
        clean_path = cfg.clean_dir / f"{key}-clean.jsonl"
        write_jsonl(clean_path, clean)
        identical = len(fl) == 0
        kinds = collections.Counter(f["kind"] for f in fl)
        report[key] = {
            "n_train": len(rows), "n_flagged": len(fl), "frac_flagged": len(fl) / max(1, len(rows)),
            "flag_kinds": dict(kinds), "n_spare": len(spare), "n_spare_flagged": len(fl_spare),
            "n_replaced": len(replaced), "n_unfilled": unfilled, "clean_path": str(clean_path),
            "clean_identical_to_original": identical,
            "max_rouge_l_observed": max([f["max_rouge_l"] or 0 for f in fl], default=0.0),
        }
        for f in fl:
            f["dataset"] = key
        all_flagged += fl
        log.info(f"{key}: {len(fl)}/{len(rows)} flagged ({dict(kinds)}), replaced {len(replaced)}, "
                 f"unfilled {unfilled} -> {clean_path.name}")

    # closest (non-flagged) similarity distribution, for the write-up
    write_jsonl(out_dir / "flagged_examples.jsonl", all_flagged)
    write_json(out_dir / "report.json", {"config": cfg.name, "n_ifeval_prompts": len(prompts),
                                         "rouge_threshold": cc.get("rouge_threshold"), "ngram": cc.get("ngram"),
                                         "datasets": report})
    try:
        import pandas as pd
        pd.DataFrame.from_dict(report, orient="index").to_csv(out_dir / "report.csv")
    except Exception:  # pragma: no cover
        pass
    mark_done(done, {"elapsed_s": t.elapsed(), "n_datasets": len(report)})
    log.info(f"Step 3 finished in {t}; report at {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
