#!/usr/bin/env bash
# Fast end-to-end smoke test (< 10 min on a single GPU).
#
# Usage:
#   ./smoke_test.sh              # single-GPU end-to-end run (configs/smoke.yaml, seed 42)
#   ./smoke_test.sh --offline    # tiny random model + mock backend (no downloads)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

case "${1:-}" in
  -h|--help)
    sed -n '2,6p' "$0"
    exit 0
    ;;
  --offline)
    shift
    exec bash "$ROOT/tests/offline_smoke.sh" "$@"
    ;;
  *)
    exec bash "$ROOT/run_all.sh" --config configs/smoke.yaml --seeds 42 "$@"
    ;;
esac
