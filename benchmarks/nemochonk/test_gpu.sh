#!/usr/bin/env bash
# Slice 2, first GPU step: the ported FP8 cache, sparse attention and index scoring
# against plain references, on GPU 0 (a 3090). Needs all 4 cards empty.
# Exit 0: all passed, 1: a test failed, was skipped, or the run stopped, 75: a card
# is busy or missing.
set -uo pipefail

limit=240
source "$(dirname "$(realpath "$0")")/guard.sh"
require_empty_cards
link_compiled_kernels
watch_kernel_log
report=$(mktemp)
tests=""

cleanup() {
  [[ -n "$tests" ]] && stop_group "$tests"
  kill "$watcher" 2>/dev/null
  rm -f "$xid" "$report"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

cd "$worktree" || exit 1
echo "== GPU tests on GPU 0 (limit ${limit}s)"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$worktree:$cache/site \
  setsid "$python" -m pytest --noconftest -v -rs --durations=5 --junitxml="$report" \
  tests/models/mistral/test_sm80_sm89_emul.py \
  tests/models/mistral/test_sm80_mqa_logits.py &
tests=$!

while kill -0 "$tests" 2>/dev/null; do
  gpu_error && exit 1
  if ((SECONDS > limit)); then
    echo "== STOP: not finished after ${limit}s"
    exit 1
  fi
  sleep 0.5
done
wait "$tests"
code=$?
gpu_error cards && exit 1
if ((code != 0)) || ! grep -q 'skipped="0"' "$report"; then
  echo "== FAILED after ${SECONDS}s: pytest exit $code, or a GPU test was skipped"
  exit 1
fi
echo "== PASS after ${SECONDS}s"
