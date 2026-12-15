#!/usr/bin/env bash
# Zip the corrected code (no venvs, data, results, git history) for upload as a Kaggle Dataset.
# Usage: bash kaggle/pack_code_for_kaggle.sh   -> ../kan_corrections_code.zip
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(cd .. && pwd)/kan_corrections_code.zip"
rm -f "$OUT"
zip -rq "$OUT" . \
  -x ".git/*" ".venv*/*" "env/*" "data/*" "results/*" "la_out/*" "figures/*" "__pycache__/*" "*/__pycache__/*" "*.pyc" ".DS_Store" "paper_asmscj/*"
# the FiberNet left-atrium mesh (2.8 MB) is needed by the atrium scripts
zip -rq "$OUT" data/la_fibernet
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
