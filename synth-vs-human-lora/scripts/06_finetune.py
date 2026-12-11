#!/usr/bin/env python
"""Step 6 - LoRA adapter fine-tuning of one target model on one dataset.

Hugging Face Transformers ``Trainer``; identical hyper-parameters across data
conditions for a given target:
  2 epochs, global batch 16 (-> 250 optimisation steps for 2,000 examples),
  lr 1e-5 cosine, 3% warm-up, bf16 autocast, gradient checkpointing,
  loss only on the assistant turn, max sequence length 2048.

Single GPU:  python scripts/06_finetune.py --config configs/full.yaml --model Qwen/Qwen2.5-3B-Instruct \
                 --data data/dolly/human_2000.jsonl --run_id qwen3b__human__s42 --seed 42
Multi GPU :  torchrun --nproc_per_node 2 scripts/06_finetune.py ... --deepspeed configs/deepspeed/zero3.json

Output: <runs_dir>/<run_id>/model/ (final LoRA adapter + tokenizer only) and
train_summary.json. No optimizer, scheduler, or intermediate training state is saved.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from synthhuman.chat_format import dtype_kwargs, template_sanity_check, tokenize_example  # noqa: E402
from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import Timer, file_sha1, get_logger, read_jsonl, set_seed, write_json  # noqa: E402

log = get_logger("06_finetune")


def is_main_process() -> bool:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="HF id or local path of the target model")
    ap.add_argument("--data", required=True, help="training jsonl (instruction/input/output)")
    ap.add_argument("--run_id", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--deepspeed", default=None, help="DeepSpeed json (multi-GPU / offload)")
    ap.add_argument("--per_device_batch_size", type=int, default=None)
    ap.add_argument("--model_dtype", default=None, help="auto | float32 | bfloat16")
    ap.add_argument("--optim", default=None)
    ap.add_argument("--max_examples", type=int, default=None, help="debug: truncate the dataset")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr = cfg.training
    seed = args.seed if args.seed is not None else cfg.seed
    epochs = args.epochs if args.epochs is not None else float(tr["epochs"])
    run_dir = cfg.runs_dir / args.run_id
    model_dir = run_dir / "model"
    done = run_dir / ".train_done"
    if done.exists() and not args.force:
        log.info(f"[{args.run_id}] training already done; skipping")
        return

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments)

    set_seed(seed)
    timer = Timer()
    ws = world_size()
    per_dev = args.per_device_batch_size or int(tr.get("per_device_batch_size", 4))
    gbs = int(tr.get("global_batch_size", 16))
    if gbs % (per_dev * ws) != 0:
        raise SystemExit(f"global_batch_size {gbs} must be divisible by per_device_batch_size*world_size = {per_dev*ws}")
    grad_accum = gbs // (per_dev * ws)
    use_ds = bool(args.deepspeed)
    dtype_name = (args.model_dtype or tr.get("model_dtype", "auto"))
    if dtype_name == "auto":
        # Adapter training needs no fp32 base-model master copy. Prefer bf16 on
        # supported CUDA hardware; retain fp32 only for CPU/older accelerators.
        dtype_name = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float32"
    torch_dtype = getattr(torch, dtype_name)
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if is_main_process():
        log.info(f"[{args.run_id}] model={args.model} data={args.data} seed={seed} epochs={epochs} "
                 f"world_size={ws} per_device={per_dev} grad_accum={grad_accum} dtype={dtype_name} "
                 f"deepspeed={args.deepspeed or '-'} bf16_autocast={bf16_ok}")

    # ------------------------------------------------------------------ data
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    ok, msg = template_sanity_check(tokenizer)
    if is_main_process():
        log.info(f"chat template check: {'OK' if ok else 'WARNING'} - {msg}")

    rows = read_jsonl(args.data)
    if args.max_examples:
        rows = rows[: args.max_examples]
    max_len = int(tr.get("max_seq_len", 2048))
    feats, n_dropped, n_trunc = [], 0, 0
    for ex in rows:
        if not (ex.get("instruction") or "").strip() or not (ex.get("output") or "").strip():
            n_dropped += 1
            continue
        f = tokenize_example(tokenizer, ex, max_len)
        if f is None:
            n_dropped += 1
            continue
        n_trunc += f.pop("truncated")
        f.pop("n_prompt_tokens")
        feats.append(f)
    if not feats:
        raise SystemExit("no usable training examples")
    from datasets import Dataset
    ds = Dataset.from_list(feats)
    ds = ds.shuffle(seed=seed)
    n_sup = sum(sum(1 for t in f["labels"] if t != -100) for f in feats)
    n_tok = sum(len(f["input_ids"]) for f in feats)
    steps_per_epoch = math.ceil(len(ds) / gbs)
    if is_main_process():
        log.info(f"{len(ds)} examples ({n_dropped} dropped, {n_trunc} truncated to {max_len}); "
                 f"{n_tok} tokens, {n_sup} supervised; ~{steps_per_epoch} steps/epoch, "
                 f"{math.ceil(steps_per_epoch*epochs)} total")

    # ------------------------------------------------------------------ trainer args (before the model:
    # with DeepSpeed ZeRO-3 this lets transformers load the weights directly in partitioned form)
    targs = make_training_args(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=epochs,
        per_device_train_batch_size=per_dev,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(tr.get("learning_rate", 1e-5)),
        lr_scheduler_type=tr.get("lr_scheduler", "cosine"),
        warmup_ratio=float(tr.get("warmup_ratio", 0.03)),
        weight_decay=float(tr.get("weight_decay", 0.0)),
        max_grad_norm=float(tr.get("max_grad_norm", 1.0)),
        bf16=bf16_ok,
        fp16=False,
        optim=args.optim or tr.get("optim", "adamw_torch"),
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        deepspeed=args.deepspeed,
        ddp_find_unused_parameters=False,
        disable_tqdm=not is_main_process(),
    )
    # ------------------------------------------------------------------ model
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation=_attn_impl(torch_dtype),
                                                 **dtype_kwargs(torch_dtype))
    model.config.use_cache = False
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    model, lora_info = add_lora_adapters(model, tr)
    if is_main_process():
        log.info("LoRA: rank=%d alpha=%d dropout=%.3f trainable=%s / total=%s (%.4f%%)",
                 lora_info["r"], lora_info["alpha"], lora_info["dropout"],
                 f"{lora_info['trainable_params']:,}", f"{lora_info['total_params']:,}",
                 100 * lora_info["trainable_params"] / max(1, lora_info["total_params"]))

    collator = DataCollatorForSeq2Seq(tokenizer, model=None, padding=True, label_pad_token_id=-100,
                                      pad_to_multiple_of=8)
    try:
        trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator,
                          processing_class=tokenizer)
    except TypeError:  # transformers < 4.46
        trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator, tokenizer=tokenizer)
    t_train = time.time()
    result = trainer.train()
    train_time = time.time() - t_train

    # ------------------------------------------------------------------ save only the final adapter, never full base weights/states.
    # PeftModel.save_pretrained writes adapter_model.safetensors + adapter_config.json.
    if trainer.is_world_process_zero():
        trainer.model.save_pretrained(str(model_dir), safe_serialization=True)
    if ws > 1:
        trainer.accelerator.wait_for_everyone()
    if is_main_process():
        tokenizer.save_pretrained(str(model_dir))
        logs = [l for l in trainer.state.log_history if "loss" in l]
        summary = {
            "run_id": args.run_id, "model": args.model, "data": args.data, "data_sha1": file_sha1(args.data),
            "n_examples": len(ds), "n_dropped": n_dropped, "n_truncated": n_trunc, "n_tokens": n_tok,
            "n_supervised_tokens": n_sup, "seed": seed, "epochs": epochs, "global_batch_size": gbs,
            "per_device_batch_size": per_dev, "grad_accum": grad_accum, "world_size": ws,
            "learning_rate": targs.learning_rate, "max_seq_len": max_len, "dtype": dtype_name,
            "deepspeed": args.deepspeed, "optim": targs.optim, "global_steps": trainer.state.global_step,
            "finetuning_method": "lora", "lora": lora_info,
            "train_loss": result.training_loss, "final_logged_loss": logs[-1]["loss"] if logs else None,
            "train_runtime_s": train_time, "sec_per_step": train_time / max(1, trainer.state.global_step),
            "gpu_count": torch.cuda.device_count(), "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "log_history": trainer.state.log_history, "total_elapsed_s": timer.elapsed(),
        }
        write_json(run_dir / "train_summary.json", summary)
        write_json(done, {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": trainer.state.global_step})
        log.info(f"[{args.run_id}] done: {trainer.state.global_step} steps, loss {result.training_loss:.4f}, "
                 f"{train_time/60:.1f} min ({summary['sec_per_step']:.2f} s/step) -> {model_dir}")


def make_training_args(**kwargs):
    """Build TrainingArguments across transformers 4.x / 5.x (e.g. warmup_ratio -> warmup_steps float)."""
    import inspect
    from transformers import TrainingArguments
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" not in params and "warmup_ratio" in kwargs:
        kwargs["warmup_steps"] = float(kwargs.pop("warmup_ratio"))  # v5: float in [0,1) = ratio of total steps
    dropped = [k for k in kwargs if k not in params]
    for k in dropped:
        log.warning(f"TrainingArguments has no '{k}' in this transformers version; ignoring it")
        kwargs.pop(k)
    return TrainingArguments(**kwargs)


def _attn_impl(torch_dtype):
    """Use FlashAttention only for dtypes it supports; otherwise use SDPA.

    The default single-GPU training path intentionally loads fp32 weights.
    FlashAttention-2 cannot execute fp32 attention, even when Trainer's bf16
    autocast is enabled, so selecting it solely because the package is installed
    makes that valid configuration fail at its first forward pass.
    """
    import torch
    if torch_dtype not in (torch.float16, torch.bfloat16):
        return "sdpa"
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def add_lora_adapters(model, training_cfg):
    """Freeze the base model and attach the configured causal-LM LoRA adapters."""
    if training_cfg.get("finetuning_method", "lora") != "lora":
        raise SystemExit("This LoRA pipeline requires training.finetuning_method: lora")
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as e:
        raise SystemExit("PEFT is required for this pipeline; run `pip install -r requirements.txt`.") from e
    targets = list(training_cfg.get("lora_target_modules") or [])
    if not targets:
        raise SystemExit("training.lora_target_modules must name at least one projection module")
    if getattr(model, "enable_input_require_grads", None):
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(training_cfg.get("lora_r", 16)),
        lora_alpha=int(training_cfg.get("lora_alpha", 32)),
        lora_dropout=float(training_cfg.get("lora_dropout", 0.05)),
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"r": lora_cfg.r, "alpha": lora_cfg.lora_alpha, "dropout": lora_cfg.lora_dropout,
                   "target_modules": targets, "trainable_params": trainable, "total_params": total}


if __name__ == "__main__":
    main()
