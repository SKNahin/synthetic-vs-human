#!/usr/bin/env bash
# Offline end-to-end test of run_all.sh: no GPU, no network, no real model.
#   * builds a tiny random chat model (scripts/make_tiny_model.py)
#   * uses the fixture datasets in tests/fixtures/ instead of Dolly / IFEval
#   * uses the `mock` generation backend for Self-Instruct + IFEval generation
#   * really runs 06_finetune.py (HF Trainer, CPU) on the tiny model
# Runs on CPU (CUDA_VISIBLE_DEVICES="" works); ~2-5 minutes.  Usage:  bash tests/offline_smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CFG=configs/_offline_tiny.yaml

python tests/fixtures/make_fixtures.py
python scripts/make_tiny_model.py --out tiny_model --corpus tests/fixtures/dolly_mini.jsonl

python - <<'EOF'
import yaml
c = yaml.safe_load(open("configs/smoke.yaml"))
c["name"] = "offline_tiny"
c["paths"] = {"data_dir": "data_offline", "runs_dir": "runs_offline", "results_dir": "results_offline"}
for k in c["models"]:
    c["models"][k]["hf_id"] = "tiny_model"
c["generation"]["backend"] = "mock"
c["evaluation"]["backend"] = "mock"
c["training"]["max_seq_len"] = 256
yaml.safe_dump(c, open("configs/_offline_tiny.yaml", "w"), sort_keys=False)
print("wrote configs/_offline_tiny.yaml")
EOF

rm -rf data_offline runs_offline results_offline
python scripts/01_prepare_data.py --config $CFG \
    --dolly_local tests/fixtures/dolly_mini.jsonl --ifeval_local tests/fixtures/ifeval_mini.jsonl
KEEP_CHECKPOINTS=0 ./run_all.sh --config $CFG --backend mock --skip-check
echo
echo "offline smoke test finished; see results_offline/summary.md"
