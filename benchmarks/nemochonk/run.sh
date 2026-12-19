#!/usr/bin/env bash
# Slice 1 of docs/specs/nemochonk-rig/spec.md. Needs all 4 cards empty.
# Exit 0: all steps ran and PASS, 1: a step failed, the run stopped, or no PASS,
# 64: usage, 75: a card is busy or missing.
set -uo pipefail

usage="usage: run.sh <results.jsonl> [--full]"
case "${1:-}" in
  -h | --help) echo "$usage"; exit 0 ;;
  "" | -*) echo "$usage" >&2; exit 64 ;;
esac
out=$(realpath -m "$1")
full=0
limit=480
case "${2:-}" in
  "") ;;
  --full) full=1 limit=1200 ;;
  *) echo "$usage" >&2; exit 64 ;;
esac
here=$(dirname "$(realpath "$0")")
python=/home/piotrks/workspace/vllm/.venv/bin/python

query=(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
memory=$(timeout 10 "${query[@]}") || {
  echo "nvidia-smi failed: $memory" >&2
  exit 75
}
if [[ $(wc -l <<<"$memory") -ne 4 ]]; then
  echo "expected 4 cards, found: $memory" >&2
  exit 75
fi
while IFS=', ' read -r index used; do
  if ((used > 1024)); then
    echo "refusing to start: GPU $index has $used MiB in use" >&2
    exit 75
  fi
done <<<"$memory"

mkdir -p "$(dirname "$out")"
[[ -e "$out" ]] && mv "$out" "$out.$(date +%Y%m%dT%H%M%S)"
touch "$out"
xid=$(mktemp)
journalctl -kf -n0 -o cat \
  > >(grep --line-buffered -E 'NVRM: Xid|fallen off the bus' >"$xid") &
watcher=$!
declare -A running=()
failed=0

cleanup() {
  kill "$watcher" "${!running[@]}" 2>/dev/null
  rm -f "$xid"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

verdict() {
  echo "== verdict after ${SECONDS}s"
  "$python" -I "$here/passline.py" "$out" || failed=1
  ((failed)) && echo "== no clean PASS: a step failed or the verdict is not PASS"
  exit "$failed"
}

stop_if_broken() {
  if [[ -s "$xid" ]]; then
    echo "== STOP: the kernel log reports a GPU error"
    cat "$xid"
  elif [[ "${1:-}" == cards && $(timeout 10 nvidia-smi -L | grep -c '^GPU') -ne 4 ]]
  then
    echo "== STOP: a card disappeared"
  else
    return
  fi
  kill "${!running[@]}" 2>/dev/null
  failed=1
  verdict
}

# start <seconds> <expected exit code> <script> <arguments...>
start() {
  local left=$((limit - SECONDS)) seconds=$1 expected=$2 script=$3
  shift 3
  if ((left < 5)); then
    echo "== SKIPPED, time limit reached: $script $*"
    failed=1
    return
  fi
  ((seconds > left)) && seconds=$left
  echo "== ${SECONDS}s: $script $* (limit ${seconds}s)"
  timeout --kill-after=5 "$seconds" \
    "$python" -I "$here/$script" "$@" --out "$out" &
  running[$!]="$expected $script $*"
}

# Wait for everything started so far.
finish() {
  local pid code expected label
  for pid in "${!running[@]}"; do
    while kill -0 "$pid" 2>/dev/null; do
      stop_if_broken
      sleep 0.5
    done
  done
  for pid in "${!running[@]}"; do
    wait "$pid"
    code=$?
    read -r expected label <<<"${running[$pid]}"
    if ((code != expected)); then
      echo "== FAILED (exit $code, 124 or 137 = timeout): $label"
      failed=1
    fi
  done
  running=()
  stop_if_broken cards
}

step() {
  start "$@"
  finish
}

arms=(half whole)
((full)) && arms+=(ep)
all_rows=(1 2 3 4 6)

for gpu in 0 1; do
  for kernel in marlin humming; do
    start 180 0 layer.py --check --gpu $gpu --kernels $kernel --arms "${arms[@]}"
  done
  start 60 0 layer.py --check --gpu $gpu --kernels dense
done
start 180 2 layer.py --check --corrupt-scale --gpu 2 --arms half --rows 1
finish

for kernel in marlin humming; do
  step 60 0 layer.py --gpu 0 --kernels $kernel
done
step 60 0 allreduce.py --gpus 1 2
step 60 0 allreduce.py --gpus 0 1
step 60 0 allreduce.py --gpus 0 3
for kernel in marlin humming; do
  step 60 0 layer.py --gpu 0 --kernels $kernel --arms half --rows 512
done
step 60 0 layer.py --gpu 0 --kernels dense
for kernel in marlin humming dense; do
  step 60 0 layer.py --gpu 1 --kernels $kernel
done

if ((full)); then
  for gpu in 0 1; do
    step 60 0 layer.py --check --gpu $gpu --kernels humming_grouped --arms ep
    for kernel in marlin humming; do
      step 120 0 layer.py --gpu $gpu --kernels $kernel --rows 1 2 4
    done
    step 180 0 layer.py --gpu $gpu --kernels marlin humming humming_grouped \
      --arms ep --rows "${all_rows[@]}" 512
    step 180 0 layer.py --full --gpu $gpu --kernels dense --rows "${all_rows[@]}"
  done
  step 120 0 allreduce.py --full --gpus 1 2
  step 120 0 allreduce.py --full --gpus 0 1
  step 120 0 allreduce.py --full --gpus 0 3
fi
verdict
