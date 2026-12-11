#!/usr/bin/env bash
# Train ONE run from the manifest and evaluate it on IFEval; skip what is already done.
#
# usage: scripts/train_and_eval_one.sh <config> <run_id> <target_hf> <data_path> <seed> <epochs> <num_gpus> <deepspeed|""> <reuse_from|"">
# env  : KEEP_CHECKPOINTS=1  keep model weights after evaluation (default: delete, ~6-16 GB each)
#        EVAL_BACKEND=vllm|hf  override the evaluation backend
#        TORCHRUN_ARGS="..."   extra args for torchrun (e.g. --master_port 29600)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="$1"; RUN_ID="$2"; TARGET_HF="$3"; DATA="$4"; SEED="$5"; EPOCHS="$6"; NGPU="$7"; DS="${8:-}"; REUSE="${9:-}"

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
MODEL_DIR="$RUNS_DIR/$RUN_ID/model"

if [[ -n "$REUSE" ]]; then
  echo "[$RUN_ID] reuses results of $REUSE (dataset identical after cleaning) - nothing to train"
  exit 0
fi
if [[ -f "$EVAL_JSON" ]]; then
  echo "[$RUN_ID] already evaluated -> $EVAL_JSON"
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
EVAL_ARGS=(scripts/07_eval_ifeval.py --config "$CONFIG" --model "$MODEL_DIR" --run_id "$RUN_ID" \
           --meta "target_hf=$TARGET_HF,seed=$SEED,data=$(basename "$DATA")")
[[ -n "${EVAL_BACKEND:-}" ]] && EVAL_ARGS+=(--backend "$EVAL_BACKEND")
python "${EVAL_ARGS[@]}"

# ---------------------------------------------------------------- cleanup
if [[ "${KEEP_CHECKPOINTS:-0}" != "1" && -f "$EVAL_JSON" ]]; then
  echo "[$RUN_ID] removing model weights ($MODEL_DIR); set KEEP_CHECKPOINTS=1 to keep them"
  rm -rf "$MODEL_DIR" "$RUNS_DIR/$RUN_ID/trainer"
fi
