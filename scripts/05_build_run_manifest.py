#!/usr/bin/env python
"""Step 5 - Enumerate every fine-tuning run (proposal Sec. 3, 5, 6).

Groups
  main     : 4 targets x (human + 4 synthetic)                    -> 20 runs, seed 42
  contam   : key conditions on contamination-cleaned data        -> 12 runs, seed 42
  seeds    : key conditions repeated with the extra seeds        -> 12 x 2 = 24 runs
  mixture  : 3B targets x {25,50,75}% synthetic x all seeds      -> 18 runs

"key conditions" (configurable) = for every target: human data + the synthetic
sets of all same-family generators (incl. the target itself) -> 3 per target.

If cleaning removed nothing from a dataset (clean == original) and
`contamination.rerun_if_identical` is false, the contam run is marked
`reuse_from=<main run id>` instead of re-training.

Writes <results_dir>/run_manifest.jsonl; `--format lines` prints '|'-separated lines for bash.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import REPO_ROOT, load_config  # noqa: E402
from synthhuman.io_utils import get_logger, read_json, write_jsonl  # noqa: E402

log = get_logger("05_manifest")


def run_id(target: str, data_key: str, seed: int) -> str:
    return f"{target}__{data_key}__s{seed}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--format", choices=["jsonl", "lines"], default="jsonl",
                    help="jsonl: write manifest file; lines: print one '|'-separated line per run to stdout")
    ap.add_argument("--groups", default="main,contam,seeds,mixture")
    ap.add_argument("--seeds", default=None, help="comma-separated training seeds to include (e.g. 42)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ex = cfg.experiments
    tr = cfg.training
    groups = set(args.groups.split(","))
    # run_all.sh supplies this from torch.cuda.device_count().  Keeping the
    # configured value as the requested maximum lets the same config run on a
    # one-GPU allocation without torchrun trying to start a nonexistent rank.
    visible_gpus = int(os.environ.get("AVAILABLE_GPU_COUNT", "0"))

    contam_report = {}
    rp = cfg.results_dir / "contamination" / "report.json"
    if rp.exists():
        contam_report = read_json(rp).get("datasets", {})

    def launcher(target):
        spec = cfg.models[target]
        if spec.is_large:
            requested, ds = int(tr.get("num_gpus_large", 2)), tr.get("deepspeed_large") or ""
        else:
            requested, ds = int(tr.get("num_gpus_small", 1)), tr.get("deepspeed_small") or ""
        return min(requested, visible_gpus) if visible_gpus else requested, ds

    def row(group, target, data_key, seed, note="", reuse_from=""):
        spec = cfg.models[target]
        n_gpus, ds = launcher(target)
        p = cfg.dataset_path(data_key)
        return {
            "run_id": run_id(target, data_key, seed), "group": group, "target": target, "target_hf": spec.hf_id,
            "family": spec.family, "size_b": spec.size_b, "data_key": data_key, "data_path": str(p),
            "seed": seed, "epochs": int(tr["epochs"]), "num_gpus": n_gpus,
            "deepspeed": str(REPO_ROOT / ds) if ds else "", "reuse_from": reuse_from, "note": note,
        }

    rows, seen = [], set()

    def add(r):
        if r["run_id"] not in seen:
            seen.add(r["run_id"])
            rows.append(r)

    targets = sorted(cfg.targets, key=lambda t: cfg.models[t].size_b)
    # ---- main matrix
    if ex.get("main_matrix", True) and "main" in groups:
        for t in targets:
            add(row("main", t, "human", cfg.seed, note="human baseline"))
            for g in cfg.generators:
                rel = "self" if g == t else ("same_family" if cfg.same_family(g, t) else "cross_family")
                add(row("main", t, f"syn-{g}", cfg.seed, note=rel))
    # ---- contamination ablation
    if ex.get("contamination_ablation", False) and "contam" in groups:
        rerun_identical = bool(cfg.contamination.get("rerun_if_identical", False))
        for t in targets:
            for dk in cfg.key_conditions(t):
                rep = contam_report.get(dk, {})
                identical = rep.get("clean_identical_to_original", None)
                reuse = ""
                note = f"clean version of {dk}"
                if identical and not rerun_identical:
                    reuse = run_id(t, dk, cfg.seed)
                    note += " (no contaminated examples found -> reuse main run)"
                elif identical is None:
                    note += " (contamination report missing)"
                add(row("contam", t, f"{dk}-clean", cfg.seed, note=note, reuse_from=reuse))
    # ---- extra seeds for key conditions
    if ex.get("multi_seed", False) and "seeds" in groups:
        for s in cfg.extra_seeds:
            for t in targets:
                for dk in cfg.key_conditions(t):
                    add(row("seeds", t, dk, s, note="repeat of key condition"))
    # ---- mixtures
    mx = ex.get("mixtures") or {}
    if mx.get("enabled", False) and "mixture" in groups:
        seeds = cfg.all_seeds if mx.get("all_seeds", True) else [cfg.seed]
        for t in mx["targets"]:
            for f in mx["synthetic_fracs"]:
                pct = int(round(100 * float(f)))
                for s in seeds:
                    add(row("mixture", t, f"mix-{t}-{pct}", s, note=f"{pct}% own synthetic"))

    if args.seeds:
        requested_seeds = {int(s.strip()) for s in args.seeds.split(",") if s.strip()}
        rows = [r for r in rows if r["seed"] in requested_seeds]

    if args.format == "lines":
        for r in rows:
            print("|".join(str(r[k]) for k in
                            ["run_id", "target_hf", "data_path", "seed", "epochs", "num_gpus", "deepspeed",
                             "reuse_from", "group"]))
        return
    write_jsonl(cfg.manifest_path, rows)
    by_group = {}
    for r in rows:
        by_group[r["group"]] = by_group.get(r["group"], 0) + 1
    n_train = sum(1 for r in rows if not r["reuse_from"])
    log.info(f"{len(rows)} runs in manifest ({by_group}); {n_train} require training, "
             f"{len(rows) - n_train} reuse an existing run. -> {cfg.manifest_path}")


if __name__ == "__main__":
    main()
