#!/usr/bin/env bash
# Fetch the official IFEval evaluator (google-research/instruction_following_eval, Apache-2.0)
# into third_party/instruction_following_eval/ so scoring uses the public code verbatim.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/instruction_following_eval"
# Pinned upstream commit (last change to instruction_following_eval: 2026-07-22, before our runs).
IFEVAL_COMMIT="${IFEVAL_COMMIT:-e6890f85757dd84e27ca6df2dd30651dafad28e0}"
BASE="https://raw.githubusercontent.com/google-research/google-research/${IFEVAL_COMMIT}/instruction_following_eval"
mkdir -p "$DEST"
for f in instructions.py instructions_registry.py instructions_util.py evaluation_lib.py; do
  if [[ -s "$DEST/$f" ]]; then
    echo "  exists: $f"
  else
    echo "  fetching $f"
    curl -fsSL --retry 3 -o "$DEST/$f" "$BASE/$f"
  fi
done
# package marker + licence note
[[ -f "$DEST/__init__.py" ]] || echo '"""Official IFEval evaluator (google-research), fetched by scripts/fetch_official_ifeval.sh"""' > "$DEST/__init__.py"
[[ -f "$DEST/LICENSE_NOTE.txt" ]] || cat > "$DEST/LICENSE_NOTE.txt" <<EOF
These files are copied unmodified from
https://github.com/google-research/google-research/tree/${IFEVAL_COMMIT}/instruction_following_eval
and are licensed under the Apache License 2.0 (Copyright 2024 The Google Research Authors).
EOF
# nltk punkt models used by instructions_util.count_sentences
rc=0
python - <<'EOF' || rc=$?
import nltk
for pkg in ("punkt_tab", "punkt"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception as e:
        print("nltk download problem:", pkg, e)
try:
    nltk.data.find("tokenizers/punkt_tab")
    print("nltk punkt_tab ok")
except LookupError:
    raise SystemExit(3)
EOF
if [[ $rc -ne 0 ]]; then
  echo "  nltk downloader failed (proxy?) - fetching punkt_tab directly from GitHub"
  NLTK_DIR="${NLTK_DATA:-$HOME/nltk_data}"
  mkdir -p "$NLTK_DIR/tokenizers"
  curl -fsSL --retry 3 -o /tmp/punkt_tab.zip \
    https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip
  python -c "import zipfile; zipfile.ZipFile('/tmp/punkt_tab.zip').extractall('$NLTK_DIR/tokenizers')"
  python -c "import nltk; nltk.data.find('tokenizers/punkt_tab'); print('nltk punkt_tab ok (manual)')"
fi
echo "IFEval evaluator ready in $DEST"
