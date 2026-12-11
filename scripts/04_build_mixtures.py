#!/usr/bin/env python
"""Step 4 - Human/synthetic mixture datasets (proposal Ablation 2).

For each mixture target T (the two 3B models) and synthetic fraction f in
{0.25, 0.5, 0.75}: build a 2,000-example set with round(f * n_c) examples of
category c taken from T's OWN synthetic data and the rest from the human set,
so every mixture keeps exactly the human category distribution.
The 0% and 100% points are the existing human and synthetic runs.

Outputs: <data_dir>/mixtures/mix-<target>-<pct>.jsonl
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import Timer, get_logger, mark_done, read_jsonl, write_json, write_jsonl  # noqa: E402

log = get_logger("04_mixtures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mx = cfg.experiments.get("mixtures") or {}
    done = cfg.mixtures_dir / ".done"
    if not mx.get("enabled", False):
        log.info("mixtures disabled in config; nothing to do")
        return
    if done.exists() and not args.force:
        log.info(f"Already done ({done}); use --force to redo.")
        return
    t = Timer()
    human = read_jsonl(cfg.human_path)
    human_by_cat = collections.defaultdict(list)
    for ex in human:
        human_by_cat[ex["category"]].append(ex)
    summary = {}
    for target in mx["targets"]:
        syn = read_jsonl(cfg.synthetic_path(target))
        syn_by_cat = collections.defaultdict(list)
        for ex in syn:
            syn_by_cat[ex["category"]].append(ex)
        for frac in mx["synthetic_fracs"]:
            pct = int(round(100 * float(frac)))
            key = f"mix-{target}-{pct}"
            rng = random.Random(cfg.seed + pct)
            rows = []
            n_syn_total = 0
            # largest-remainder allocation so the TOTAL synthetic count is exactly round(frac * N)
            n_total_syn = int(round(float(frac) * len(human)))
            raw = {c: float(frac) * len(h) for c, h in human_by_cat.items()}
            n_syn_by_cat = {c: int(v) for c, v in raw.items()}
            for c in sorted(raw, key=lambda c: raw[c] - int(raw[c]), reverse=True):
                if sum(n_syn_by_cat.values()) >= n_total_syn:
                    break
                n_syn_by_cat[c] += 1
            for c, h_rows in sorted(human_by_cat.items()):
                n_c = len(h_rows)
                n_s = n_syn_by_cat[c]
                s_pool = list(syn_by_cat.get(c, []))
                if len(s_pool) < n_s:
                    log.warning(f"{key}: category {c} has only {len(s_pool)} synthetic examples for {n_s}")
                    n_s = len(s_pool)
                rng.shuffle(s_pool)
                h_pool = list(h_rows)
                rng.shuffle(h_pool)
                rows += s_pool[:n_s] + h_pool[: n_c - n_s]
                n_syn_total += n_s
            rng.shuffle(rows)
            path = cfg.mixtures_dir / f"{key}.jsonl"
            write_jsonl(path, rows)
            summary[key] = {"target": target, "synthetic_frac_requested": frac,
                            "synthetic_frac_actual": n_syn_total / len(rows), "n": len(rows),
                            "n_synthetic": n_syn_total, "n_human": len(rows) - n_syn_total, "path": str(path)}
            log.info(f"{key}: {len(rows)} examples, {n_syn_total} synthetic ({n_syn_total/len(rows):.1%})")
    write_json(cfg.mixtures_dir / "summary.json", summary)
    mark_done(done, {"n_mixtures": len(summary), "elapsed_s": t.elapsed()})
    log.info(f"Step 4 finished in {t}")


if __name__ == "__main__":
    main()
