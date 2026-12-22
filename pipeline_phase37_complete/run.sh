#!/usr/bin/env bash
# Same actions as the Makefile, also works without GNU Make.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
set -a
source ./config.sh
set +a
py=${PYTHON:-python3}
export OMP_NUM_THREADS="$AMAZON_THREADS" OPENBLAS_NUM_THREADS="$AMAZON_THREADS" MKL_NUM_THREADS="$AMAZON_THREADS"
export PYTHONUNBUFFERED=1
case "${1:-help}" in
  help|-h|--help)
    printf '%s\n' \
      'Configure paths in config.sh. Use make ACTION or bash run.sh ACTION.' \
      '  setup        Install Python dependencies in the active environment' \
      '  download     Download MiniLM to MODEL_DIR (once, unless already local)' \
      '  data         Convert, clean, engineer features, split, label and embed' \
      '  split        Stop after temporal and item splits (small samples)' \
      '  prepare      Like data, without embedding' \
      '  embed        Create or reuse the search catalogue, vectors and PCA' \
      '  train        Fit and save C (cross-category) and D (same-category)' \
      '  train-c2     Optional hard-negative model after train; tune on validation' \
      '  train-e      Fit partner retrieval and LambdaMART; tune on validation' \
      '  phase36      Fit MP and controls; compare C and C2 on validation only' \
      '  phase37      Validate saved C, C2, MP and score correction on shared eligible pools' \
      '  test         Evaluate saved models only; print and save test results' \
      '  compare      Compare saved C, C2 and E on the same cross-category test queries' \
      '  search       Find catalogue products by title, subtitle or parent ASIN' \
      '  find         Search, select a product and show both suggestion lists' \
      '  suggest      Recommend directly for a known parent ASIN' \
      '  status       List key files in this run' \
      '  all          Run data, then train, then test' \
      '  smoke        End-to-end test with temporary synthetic data, no downloads' \
      '' 'Examples:' '  make find Q="ThinkPad T14" PICK=1 K=5' \
      '  bash run.sh find "ThinkPad T14"' '  make suggest ASIN=B012345678' \
      '  make test CROSS=e TASK=cross QUERIES=500' ;;
  setup)
    if [[ $ENCODER == hash ]]; then exec "$py" -m pip install -r requirements-core.txt; fi
    exec "$py" -m pip install -r requirements.txt ;;
  download)
    exec "$py" -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id="sentence-transformers/all-MiniLM-L6-v2", local_dir=os.environ["MODEL_DIR"], allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*"])' ;;
  all)
    if [[ $CROSS == mp ]]; then echo 'MP is validation-only: use bash run.sh phase36.' >&2; exit 2; fi
    for action in data train; do "$py" -m amazon_recs "$action"; done
    if [[ $TASK != same && $CROSS != c ]]; then "$py" -m amazon_recs "train-$CROSS"; fi
    exec "$py" -m amazon_recs test ;;
  smoke) exec "$py" tests/smoke.py ;;
  *) exec "$py" -m amazon_recs "$@" ;;
esac
