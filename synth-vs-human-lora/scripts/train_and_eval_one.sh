#!/usr/bin/env bash
# Train ONE run from the manifest and evaluate it on IFEval; skip what is already done.
#
# usage: scripts/train_and_eval_one.sh <config> <run_id> <target_hf> <data_path> <seed> <epochs> <num_gpus> <deepspeed|""> <reuse_from|"">
# env  : KEEP_CHECKPOINTS=1  keep final LoRA adapters after evaluation (default: keep)
#        EVAL_BACKEND=vllm|hf  override the evaluation backend
#        TORCHRUN_ARGS="..."   extra args for torchrun (e.g. --master_port 29600)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="$1"; RUN_ID="$2"; TARGET_HF="$3"; DATA="$4"; SEED="$5"; EPOCHS="$6"; NGPU="$7"; DS="${8:-}"; REUSE="${9:-}"

# Native PyTorch DDP is sufficient for these LoRA adapters and avoids building
# DeepSpeed CUDA extensions against the cluster toolkit.  Set
# USE_DEEPSPEED=1 only in an environment where DeepSpeed and torch use the
# same CUDA major/minor version.
if [[ -n "$DS" && "${USE_DEEPSPEED:-0}" != "1" ]]; then
  echo "[$RUN_ID] DeepSpeed disabled (native DDP is the default for LoRA; set USE_DEEPSPEED=1 to override)"
  DS=""
fi

# A manifest may have been produced on a two-GPU node and resumed on a
# one-GPU allocation.  Cap the launcher at what this job can actually see.
VISIBLE_GPUS="${AVAILABLE_GPU_COUNT:-$(python -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')}"
if [[ "$VISIBLE_GPUS" -lt 1 ]]; then
  echo "[$RUN_ID] ERROR: no CUDA GPU is visible" >&2
  exit 1
fi
if [[ "$NGPU" -gt "$VISIBLE_GPUS" ]]; then
  echo "[$RUN_ID] requested $NGPU GPU(s), but only $VISIBLE_GPUS visible; using $VISIBLE_GPUS"
  NGPU="$VISIBLE_GPUS"
fi

RESULTS_DIR="$(python - "$CONFIG" <<'EOF'
import sys; sys.path.insert(0, ".")
from synthhuman.config import load_config
c = load_config(sys.argv[1]); print(c.results_dir)
EOF
)"
RUNS_DIR="$(python - "$CONFIG" <<'EOF'
import sys; sys.path.insert(0, ".")
from synthhuman.config import load_config
c = load_config(sys.argv[1]); print(c.runs_dir)
EOF
)"
EVAL_JSON="$RESULTS_DIR/eval/$RUN_ID.json"
SQUAD_JSON="$RESULTS_DIR/squad_v2/$RUN_ID.json"
MODEL_DIR="$RUNS_DIR/$RUN_ID/model"

if [[ -n "$REUSE" ]]; then
  echo "[$RUN_ID] reuses results of $REUSE (dataset identical after cleaning) - nothing to train"
  exit 0
fi
if [[ -f "$EVAL_JSON" && -f "$SQUAD_JSON" ]]; then
  echo "[$RUN_ID] already evaluated on IFEval and SQuAD"
  exit 0
fi

echo "=================================================================="
echo "[$RUN_ID] model=$TARGET_HF data=$DATA seed=$SEED epochs=$EPOCHS gpus=$NGPU deepspeed=${DS:-none}"
echo "=================================================================="

# ---------------------------------------------------------------- train
if [[ ! -f "$RUNS_DIR/$RUN_ID/.train_done" ]]; then
  TRAIN_ARGS=(scripts/06_finetune.py --config "$CONFIG" --model "$TARGET_HF" --data "$DATA" \
              --run_id "$RUN_ID" --seed "$SEED" --epochs "$EPOCHS")
  [[ -n "$DS" ]] && TRAIN_ARGS+=(--deepspeed "$DS")
  if [[ "$NGPU" -gt 1 ]]; then
    torchrun --nproc_per_node "$NGPU" ${TORCHRUN_ARGS:-} "${TRAIN_ARGS[@]}"
  else
    python "${TRAIN_ARGS[@]}"
  fi
else
  echo "[$RUN_ID] training already done"
fi

# ---------------------------------------------------------------- eval
EVAL_ARGS=(scripts/07_eval_ifeval.py --config "$CONFIG" --model "$TARGET_HF" --lora_adapter "$MODEL_DIR" --run_id "$RUN_ID" \
           --meta "target_hf=$TARGET_HF,seed=$SEED,data=$(basename "$DATA")" --also_squad)
[[ -n "${EVAL_BACKEND:-}" ]] && EVAL_ARGS+=(--backend "$EVAL_BACKEND")
python "${EVAL_ARGS[@]}"

# Deterministic closed-QA complement: fixed answerable SQuAD-v2 subset,
# scored by Exact Match and token F1.
# When a legacy IFEval result already exists, 07_eval_ifeval exits before it
# can share the engine; fill only that missing SQuAD result once.  New runs
# always use the shared engine above.
if [[ ! -f "$SQUAD_JSON" ]]; then
  SQUAD_ARGS=(scripts/07_eval_squad.py --config "$CONFIG" --model "$TARGET_HF" --lora_adapter "$MODEL_DIR" --run_id "$RUN_ID")
  [[ -n "${EVAL_BACKEND:-}" ]] && SQUAD_ARGS+=(--backend "$EVAL_BACKEND")
  python "${SQUAD_ARGS[@]}"
fi

# ---------------------------------------------------------------- cleanup
# No Trainer checkpoints are saved. Remove transient Trainer files while retaining
# the small final adapter by default for additional evaluations.
if [[ -f "$EVAL_JSON" && -f "$SQUAD_JSON" ]]; then
  rm -rf "$RUNS_DIR/$RUN_ID/trainer"
fi
if [[ "${KEEP_CHECKPOINTS:-1}" != "1" && -f "$EVAL_JSON" ]]; then
  echo "[$RUN_ID] removing final LoRA adapter ($MODEL_DIR)"
  rm -rf "$MODEL_DIR"
fi
