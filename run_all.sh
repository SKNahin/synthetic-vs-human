#!/usr/bin/env bash
# =============================================================================
# run_all.sh - run the full SFT and/or LoRA studies end to end.
#
#   ./run_all.sh                                    # run both studies (configs/full.yaml)
#   ./run_all.sh --study sft                        # only full-parameter SFT (synth-vs-human)
#   ./run_all.sh --study lora                       # only LoRA study (synth-vs-human-lora)
#   ./run_all.sh --study lora --seeds 42            # only LoRA runs assigned to seed 42
#   ./run_all.sh --config configs/fallback.yaml     # single-GPU fallback (< 2 h)
#   ./run_all.sh --config configs/smoke.yaml        # tiny smoke test of the pipeline
#   ./run_all.sh --backend hf                       # no vLLM (slow; smoke tests / CPU)
#   ./run_all.sh --groups main,seeds                # only some run groups
#   ./run_all.sh --force                            # redo finished steps
#
# Every step is idempotent: finished steps/runs are skipped, so you can re-launch
# after a crash or a SLURM time-out and it continues where it stopped.
#
# Environment variables
#   HF_TOKEN=...          Hugging Face token (Llama checkpoints are gated)
#   KEEP_CHECKPOINTS=1    SFT default: 0 (delete after IFEval); LoRA default: 1 (keep adapters)
#   CUDA_VISIBLE_DEVICES  which GPUs to use
#   TORCHRUN_ARGS         extra torchrun args for multi-GPU runs
# =============================================================================
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STUDY="all"         # all | sft | lora
CONFIG="configs/full.yaml"
BACKEND=""          # vllm | hf ; empty = use the config
FORCE=""
RUN_GROUPS="main,contam,seeds,mixture"
SEEDS=""
SKIP_CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --study)      STUDY="$2"; shift 2 ;;
    --config)     CONFIG="$2"; shift 2 ;;
    --backend)    BACKEND="$2"; shift 2 ;;
    --groups)     RUN_GROUPS="$2"; shift 2 ;;
    --seeds)      SEEDS="$2"; shift 2 ;;
    --force)      FORCE="--force"; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    -h|--help)    sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 1 ;;
  esac
done

case "$STUDY" in
  all|sft|lora) ;;
  *) echo "unknown --study: $STUDY (expected: all, sft, or lora)" >&2; exit 1 ;;
esac

run_sft() (
  ROOT="$REPO_ROOT/synth-vs-human"
  cd "$ROOT"

  # Keep large Hugging Face model/dataset downloads with this project by default,
  # rather than in the user's home-directory cache.  An explicitly supplied
  # HF_HOME still wins (useful for a shared high-capacity cache on a cluster).
  export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
  mkdir -p "$HF_HOME"

  BK=(); [[ -n "$BACKEND" ]] && BK=(--backend "$BACKEND")
  export EVAL_BACKEND="${BACKEND:-${EVAL_BACKEND:-}}"
  export PYTHONUNBUFFERED=1
  export TOKENIZERS_PARALLELISM=false

  RESULTS_DIR="$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(load_config('$CONFIG').results_dir)")"
  mkdir -p "$RESULTS_DIR/logs"
  LOG="$RESULTS_DIR/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee -a "$LOG") 2>&1
  T0=$(date +%s)
  step() { echo; echo "################  $(date '+%F %T')  [SFT] STEP $1  ################"; }

  GENERATORS=$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(' '.join(load_config('$CONFIG').generators))")
  TARGETS=$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; c=load_config('$CONFIG'); print(' '.join(f'{t}:{c.models[t].hf_id}' for t in c.targets))")
  echo "study=sft config=$CONFIG backend=${BACKEND:-<config>} results=$RESULTS_DIR hf_cache=$HF_HOME log=$LOG"
  echo "generators: $GENERATORS"
  echo "targets   : $TARGETS"

  # ---------------------------------------------------------------- 0. environment
  step "0/8 environment check + official IFEval evaluator"
  bash scripts/fetch_official_ifeval.sh
  if [[ "$SKIP_CHECK" == 0 ]]; then
    python scripts/00_check_env.py --config "$CONFIG" "${BK[@]}" || { echo "environment problems - fix them or pass --skip-check"; exit 1; }
  fi

  # ---------------------------------------------------------------- 1. data
  step "1/8 prepare Dolly seeds / human set / IFEval"
  python scripts/01_prepare_data.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 2. synthetic data (vLLM)
  step "2/8 Self-Instruct synthetic data generation (one generator at a time, vLLM)"
  for G in $GENERATORS; do
    python scripts/02_generate_synthetic.py --config "$CONFIG" --generator "$G" "${BK[@]}" $FORCE
  done

  # ---------------------------------------------------------------- 3. contamination
  step "3/8 contamination check vs IFEval + cleaned datasets"
  python scripts/03_contamination_check.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 4. mixtures
  step "4/8 human/synthetic mixture datasets"
  python scripts/04_build_mixtures.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 5. manifest
  step "5/8 run manifest"
  python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS"

  # ---------------------------------------------------------------- 6. baselines (no fine-tuning)
  step "6/8 IFEval on the original (un-tuned) models"
  for TT in $TARGETS; do
    KEY="${TT%%:*}"; HF="${TT#*:}"
    python scripts/07_eval_ifeval.py --config "$CONFIG" --model "$HF" --run_id "${KEY}__base" "${BK[@]}" --meta "target_hf=$HF,baseline=1"
  done

  # ---------------------------------------------------------------- 7. fine-tune + evaluate every run
  step "7/8 fine-tuning runs (train -> IFEval -> cleanup), in manifest order"
  N_TOTAL=$(python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS" --format lines | wc -l)
  I=0
  while IFS='|' read -r RUN_ID TARGET_HF DATA SEED EPOCHS NGPU DS REUSE GROUP; do
    I=$((I+1))
    echo; echo ">>> run $I / $N_TOTAL  [$GROUP]  $RUN_ID   ($(date '+%F %T'))"
    bash scripts/train_and_eval_one.sh "$CONFIG" "$RUN_ID" "$TARGET_HF" "$DATA" "$SEED" "$EPOCHS" "$NGPU" "$DS" "$REUSE" < /dev/null
    # keep the tables fresh so partial results are always available
    python scripts/08_aggregate_results.py --config "$CONFIG" --no_figures > /dev/null 2>&1 || true
  done < <(python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS" --format lines)

  # ---------------------------------------------------------------- 8. aggregate
  step "8/8 aggregate tables, figures and summary"
  python scripts/08_aggregate_results.py --config "$CONFIG"

  echo
  echo "=============================================================================="
  echo "[SFT] ALL DONE in $(( ($(date +%s) - T0) / 60 )) min."
  echo "  summary : $RESULTS_DIR/summary.md"
  echo "  tables  : $RESULTS_DIR/tables/"
  echo "  figures : $RESULTS_DIR/figures/"
  echo "  per-run : $RESULTS_DIR/eval/<run_id>.json (+ .responses.jsonl)"
  echo "  data    : $(dirname "$RESULTS_DIR")/$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(load_config('$CONFIG').data_dir.name)")/"
  echo "  log     : $LOG"
  echo "=============================================================================="
)

run_lora() (
  ROOT="$REPO_ROOT/synth-vs-human-lora"
  cd "$ROOT"
  # sitecustomize.py supplies the B200 vLLM-LoRA workaround in the separately
  # spawned vLLM EngineCore process as well as this controller process.
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

  # Keep large Hugging Face model/dataset downloads with this project by default,
  # rather than in the user's home-directory cache.  An explicitly supplied
  # HF_HOME still wins (useful for a shared high-capacity cache on a cluster).
  export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
  mkdir -p "$HF_HOME"
  # Keep Triton's compile cache off $HOME/NFS too.  This also gives the B200
  # LoRA workaround a fresh project-local kernel cache after a failed compile.
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/triton_cache_b200_lora_fix}"
  mkdir -p "$TRITON_CACHE_DIR"

  BK=(); [[ -n "$BACKEND" ]] && BK=(--backend "$BACKEND")
  SEED_ARGS=(); [[ -n "$SEEDS" ]] && SEED_ARGS=(--seeds "$SEEDS")
  export EVAL_BACKEND="${BACKEND:-${EVAL_BACKEND:-}}"
  export KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-1}"
  export PYTHONUNBUFFERED=1
  export TOKENIZERS_PARALLELISM=false
  export AVAILABLE_GPU_COUNT="$(python -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
  if [[ "$AVAILABLE_GPU_COUNT" -lt 1 ]]; then
    echo "ERROR: no CUDA GPU is visible. Set CUDA_VISIBLE_DEVICES or request a GPU allocation." >&2
    exit 1
  fi

  RESULTS_DIR="$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(load_config('$CONFIG').results_dir)")"
  mkdir -p "$RESULTS_DIR/logs"
  LOG="$RESULTS_DIR/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
  # A stable, cumulative log is convenient for sharing the latest failure, while
  # the timestamped log keeps an unambiguous record for each individual run.
  LOG_TXT="$ROOT/log.txt"
  exec > >(tee -a "$LOG" "$LOG_TXT") 2>&1
  T0=$(date +%s)
  step() { echo; echo "################  $(date '+%F %T')  [LoRA] STEP $1  ################"; }

  GENERATORS=$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(' '.join(load_config('$CONFIG').generators))")
  TARGETS=$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; c=load_config('$CONFIG'); print(' '.join(f'{t}:{c.models[t].hf_id}' for t in c.targets))")
  echo "study=lora config=$CONFIG backend=${BACKEND:-<config>} visible_gpus=$AVAILABLE_GPU_COUNT results=$RESULTS_DIR hf_cache=$HF_HOME triton_cache=$TRITON_CACHE_DIR keep_adapters=$KEEP_CHECKPOINTS log=$LOG cumulative_log=$LOG_TXT"
  echo "generators: $GENERATORS"
  echo "targets   : $TARGETS"

  # ---------------------------------------------------------------- 0. environment
  step "0/8 environment check + official IFEval evaluator"
  bash scripts/fetch_official_ifeval.sh
  if [[ "$SKIP_CHECK" == 0 ]]; then
    python scripts/00_check_env.py --config "$CONFIG" "${BK[@]}" || { echo "environment problems - fix them or pass --skip-check"; exit 1; }
  fi

  # ---------------------------------------------------------------- 1. data
  step "1/8 prepare Dolly seeds / human set / IFEval"
  python scripts/01_prepare_data.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 2. synthetic data (vLLM)
  step "2/8 Self-Instruct synthetic data generation (one generator at a time, vLLM)"
  for G in $GENERATORS; do
    python scripts/02_generate_synthetic.py --config "$CONFIG" --generator "$G" "${BK[@]}" $FORCE
  done

  # ---------------------------------------------------------------- 3. contamination
  step "3/8 contamination check vs IFEval + cleaned datasets"
  python scripts/03_contamination_check.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 4. mixtures
  step "4/8 human/synthetic mixture datasets"
  python scripts/04_build_mixtures.py --config "$CONFIG" $FORCE

  # ---------------------------------------------------------------- 5. manifest
  step "5/8 run manifest"
  python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS" "${SEED_ARGS[@]}"

  # ---------------------------------------------------------------- 6. baselines (no fine-tuning)
  step "6/8 IFEval on the original (un-tuned) models"
  for TT in $TARGETS; do
    KEY="${TT%%:*}"; HF="${TT#*:}"
    python scripts/07_eval_ifeval.py --config "$CONFIG" --model "$HF" --run_id "${KEY}__base" "${BK[@]}" --meta "target_hf=$HF,baseline=1" --also_squad
  done

  # ---------------------------------------------------------------- 7. fine-tune + evaluate every run
  step "7/8 fine-tuning runs (train -> IFEval -> cleanup), in manifest order"
  N_TOTAL=$(python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS" "${SEED_ARGS[@]}" --format lines | wc -l)
  I=0
  while IFS='|' read -r RUN_ID TARGET_HF DATA SEED EPOCHS NGPU DS REUSE GROUP; do
    I=$((I+1))
    echo; echo ">>> run $I / $N_TOTAL  [$GROUP]  $RUN_ID   ($(date '+%F %T'))"
    bash scripts/train_and_eval_one.sh "$CONFIG" "$RUN_ID" "$TARGET_HF" "$DATA" "$SEED" "$EPOCHS" "$NGPU" "$DS" "$REUSE" < /dev/null
    # Refresh write-up material after every run.  The partial summary is always
    # current; a seed snapshot is frozen once every run assigned to that seed is
    # complete, so it remains citable while later seeds continue.
    python scripts/08_aggregate_results.py --config "$CONFIG" --no_figures || true
    python scripts/09_save_progress_summary.py --config "$CONFIG" --seed "$SEED" || true
  done < <(python scripts/05_build_run_manifest.py --config "$CONFIG" --groups "$RUN_GROUPS" "${SEED_ARGS[@]}" --format lines)

  # ---------------------------------------------------------------- 8. aggregate
  step "8/8 aggregate tables, figures and summary"
  python scripts/08_aggregate_results.py --config "$CONFIG"

  echo
  echo "=============================================================================="
  echo "[LoRA] ALL DONE in $(( ($(date +%s) - T0) / 60 )) min."
  echo "  summary : $RESULTS_DIR/summary.md"
  echo "  live    : $RESULTS_DIR/summary_partial.md"
  echo "  seeds   : $RESULTS_DIR/seed_summaries/summary_after_seed_<seed>.md"
  echo "  tables  : $RESULTS_DIR/tables/"
  echo "  figures : $RESULTS_DIR/figures/"
  echo "  per-run : $RESULTS_DIR/eval/<run_id>.json (+ .responses.jsonl)"
  echo "  data    : $(dirname "$RESULTS_DIR")/$(python -c "import sys; sys.path.insert(0,'.'); from synthhuman.config import load_config; print(load_config('$CONFIG').data_dir.name)")/"
  echo "  log     : $LOG"
  echo "=============================================================================="
)

if [[ "$STUDY" == "all" || "$STUDY" == "sft" ]]; then
  run_sft
fi

if [[ "$STUDY" == "all" || "$STUDY" == "lora" ]]; then
  run_lora
fi
