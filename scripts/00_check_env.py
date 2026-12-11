#!/usr/bin/env python
"""Step 0 - Sanity-check the environment before burning GPU hours.

Checks: Python packages, CUDA devices, HF token / gated-model access, IFEval
checker code, and (optionally) that each model in the config can be resolved.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.config import REPO_ROOT, load_config  # noqa: E402


def check_import(name, extra=""):
    try:
        mod = importlib.import_module(name)
        v = getattr(mod, "__version__", "")
        print(f"  [ok]   {name:<18} {v} {extra}")
        return True
    except Exception as e:
        print(f"  [MISS] {name:<18} ({e.__class__.__name__}) {extra}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--check_models", action="store_true", help="try to resolve every model config on the Hub")
    args = ap.parse_args()
    cfg = load_config(args.config)
    backend = args.backend or cfg.generation.get("backend", "vllm")
    ok = True
    print(f"== config: {cfg.path} (name={cfg.name})")
    print("== python packages")
    ok &= check_import("torch")
    ok &= check_import("transformers")
    ok &= check_import("datasets")
    ok &= check_import("accelerate")
    ok &= check_import("peft", "<- LoRA adapter training/evaluation")
    ok &= check_import("yaml", "(pyyaml)")
    ok &= check_import("pandas")
    ok &= check_import("matplotlib")
    ok &= check_import("nltk")
    ok &= check_import("langdetect")
    ok &= check_import("immutabledict")
    ok &= check_import("absl", "(absl-py)")
    if backend == "vllm":
        ok &= check_import("vllm", "<- generation/eval backend")
    else:
        print(f"  [info] backend={backend}: vLLM not required")
    needs_ds = any(cfg.models[t].is_large for t in cfg.targets) and cfg.training.get("deepspeed_large")
    if needs_ds:
        ok &= check_import("deepspeed", "<- needed for the 7B/8B targets")
    check_import("flash_attn", "(optional)")
    check_import("bitsandbytes", "(optional, 8-bit AdamW)")

    print("== IFEval checker")
    tp = REPO_ROOT / "third_party" / "instruction_following_eval" / "instructions_registry.py"
    if tp.exists():
        print(f"  [ok]   official google-research code at {tp.parent}")
    else:
        try:
            importlib.import_module("lm_eval.tasks.ifeval.instructions_registry")
            print("  [ok]   lm_eval.tasks.ifeval available (official code not fetched)")
        except Exception:
            print("  [MISS] run: bash scripts/fetch_official_ifeval.sh")
            ok = False

    print("== GPUs")
    try:
        import torch
        n = torch.cuda.device_count()
        if n == 0:
            print("  [WARN] no CUDA device visible (fine for --backend hf smoke tests on CPU)")
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print(f"  [ok]   cuda:{i} {p.name} {p.total_memory/2**30:.0f} GB")
        if n:
            largest = max(cfg.models[t].size_b for t in cfg.targets)
            need = cfg.training.get("num_gpus_large", 2) if any(cfg.models[t].is_large for t in cfg.targets) else 1
            if n < need:
                print(f"  [WARN] config expects {need} GPUs for the largest target ({largest}B) but {n} visible")
    except Exception as e:
        print(f"  [WARN] torch cuda check failed: {e}")
    for tool in ("torchrun", "nvidia-smi"):
        print(f"  [{'ok' if shutil.which(tool) else 'MISS'}]   {tool}")

    print("== Hugging Face access")
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    gated = [m.hf_id for m in cfg.models.values() if m.hf_id.startswith("meta-llama/")]
    if gated and not tok:
        try:
            from huggingface_hub import HfFolder
            tok = HfFolder.get_token()
        except Exception:
            tok = None
    print(f"  [{'ok' if tok else 'WARN'}]   HF token {'found' if tok else 'not found'}"
          f"{' (Llama models are gated: export HF_TOKEN=... or huggingface-cli login)' if gated and not tok else ''}")
    if args.check_models:
        from huggingface_hub import model_info
        for key, m in cfg.models.items():
            try:
                info = model_info(m.hf_id, token=tok)
                print(f"  [ok]   {key:<8} {m.hf_id} ({'gated' if info.gated else 'public'})")
            except Exception as e:
                print(f"  [FAIL] {key:<8} {m.hf_id}: {e.__class__.__name__}: {str(e)[:120]}")
                ok = False
    print("== result:", "OK" if ok else "PROBLEMS FOUND (see [MISS]/[FAIL] above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
