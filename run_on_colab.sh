#!/bin/bash
# Run one dataset and model on a free Colab T4, with the standard and the CoT prompt.
# Usage: ./run_on_colab.sh gsm8k Qwen/Qwen2.5-0.5B-Instruct 20
set -euo pipefail
cd "$(dirname "$0")"

DATASET=$1
MODEL=$2
LIMIT=$3
PROMPTS="math_standard math_cot"
SESSION=cot
ARCHIVES=$(mktemp -d)

save_results() {
  echo '!tar -czf /content/results.tgz -C /content/cot-project results' | colab exec -s "$SESSION" &&
    colab download -s "$SESSION" /content/results.tgz "$ARCHIVES/results.tgz" &&
    tar -xzf "$ARCHIVES/results.tgz"
}

# Runs at the end, also after an error. A stopped run can then continue later.
finish() {
  save_results || echo "Could not download the results."
  colab stop -s "$SESSION"
  rm -rf "$ARCHIVES"
}

mkdir -p results
colab new -s "$SESSION" --gpu T4
trap finish EXIT

COPYFILE_DISABLE=1 tar --no-xattrs -czf "$ARCHIVES/project.tgz" --exclude __pycache__ ./*.py prompts results
colab upload -s "$SESSION" "$ARCHIVES/project.tgz" /content/project.tgz
colab exec -s "$SESSION" -f colab_job.py --timeout 900 \
  --env DATASET="$DATASET" --env MODEL="$MODEL" --env LIMIT="$LIMIT" --env PROMPTS="$PROMPTS"
