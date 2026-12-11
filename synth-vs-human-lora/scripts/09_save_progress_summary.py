#!/usr/bin/env python
"""Save write-up-ready aggregation milestones during a resumable experiment."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import get_logger, read_jsonl  # noqa: E402

log = get_logger("09_progress_summary")


def has_result(cfg, run_id: str) -> bool:
    return (cfg.eval_dir / f"{run_id}.json").is_file()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    summary = cfg.results_dir / "summary.md"
    if not summary.is_file():
        log.warning("no summary.md yet; no progress snapshot written")
        return

    # This is overwritten after every completed run and is the best file to
    # consult while the study is still progressing.
    partial = cfg.results_dir / "summary_partial.md"
    shutil.copy2(summary, partial)

    manifest = list(read_jsonl(cfg.manifest_path)) if cfg.manifest_path.is_file() else []
    seed_rows = [r for r in manifest if r.get("seed") == args.seed]
    if not seed_rows:
        log.info("updated %s (no manifest rows for seed %s)", partial, args.seed)
        return

    # A reuse row is complete when its source result exists; it intentionally
    # has no separate evaluation JSON.
    complete = all(
        has_result(cfg, r.get("reuse_from") or r["run_id"])
        for r in seed_rows
    )
    if not complete:
        done = sum(has_result(cfg, r.get("reuse_from") or r["run_id"]) for r in seed_rows)
        log.info("updated %s; seed %s is %d/%d complete", partial, args.seed, done, len(seed_rows))
        return

    snapshots = cfg.results_dir / "seed_summaries"
    snapshots.mkdir(parents=True, exist_ok=True)
    frozen = snapshots / f"summary_after_seed_{args.seed}.md"
    if not frozen.exists():
        shutil.copy2(summary, frozen)
        log.info("seed %s complete: saved frozen summary -> %s", args.seed, frozen)
    else:
        log.info("seed %s was already snapshotted -> %s", args.seed, frozen)


if __name__ == "__main__":
    main()
