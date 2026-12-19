#!/usr/bin/env bash
# Slice 2: load NemoChonk on the 4 cards (TP2 x PP2, no drafts), ask one question at
# temperature 0, stop the server. Needs all 4 cards empty.
# Extra arguments go to `vllm serve`, e.g. --moe-backend marlin or --no-enforce-eager.
# Exit 0: right answer, 1: wrong answer, crash, GPU error or timeout, 75: a card is
# busy or missing, or the port is taken.
set -uo pipefail

model=/media/piotrks/d1tb/models/NemoChonk-Nano-95B-A7B-Preview
name=nemochonk
port=18084
limit=1200
stall_limit=240
progress_every=10
url=http://127.0.0.1:$port
here=$(dirname "$(realpath "$0")")
source "$here/guard.sh"

require_empty_cards
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
  echo "refusing to start: port $port is taken" >&2
  exit 75
fi
link_compiled_kernels
mkdir -p "$cache/logs"
log=$cache/logs/boot-$(date +%Y%m%dT%H%M%S).log
server=""
watch_kernel_log

cleanup() {
  if [[ -n "$server" ]]; then
    echo "== ${SECONDS}s: stopping the server"
    stop_group "$server"
    echo "== GPU memory used after stop, MiB: $(gpu_memory | tr '\n' ' ')"
  fi
  kill "$watcher" 2>/dev/null
  rm -f "$xid"
  echo "== log: $log"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

give_up() {
  echo "== ${SECONDS}s: STOP: $1"
  grep -E 'Error|error:|Traceback' "$log" | tail -n 8 | cut -c1-300
  echo "== last log lines"
  tail -n 15 "$log" | cut -c1-300
  exit 1
}

stop_if_broken() {
  gpu_error "$@" && give_up "GPU error"
  kill -0 "$server" 2>/dev/null || give_up "the server process ended"
  ((SECONDS < limit)) || give_up "not finished after ${limit}s"
}

echo "== starting $name on $url, log $log (limit ${limit}s)"
cd "$worktree" || exit 1
env -u VLLM_API_KEY \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,3,1,2 \
  NCCL_CUMEM_ENABLE=0 VLLM_PP_LAYER_PARTITION=20,20 \
  VLLM_ALLREDUCE_USE_PINNED_HOST=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  VLLM_CACHE_ROOT="$cache/vllm-cache" VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$worktree:$cache/site" \
  setsid "$python" -m vllm.entrypoints.cli.main serve "$model" \
  --served-model-name "$name" --host 127.0.0.1 --port "$port" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 \
  --distributed-executor-backend mp --moe-backend humming --enforce-eager \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image":0,"video":0}' \
  "$@" >"$log" 2>&1 &
server=$!

seen=""
changed=0
next=0
until curl -sf -m 2 -o /dev/null "$url/health"; do
  stop_if_broken
  if ((SECONDS >= next)); then
    stop_if_broken cards
    next=$((SECONDS + progress_every))
    memory=$(gpu_memory | cut -d, -f2 | tr -d '\n')
    state="$(stat -c %s "$log") $memory"
    [[ "$state" != "$seen" ]] && changed=$SECONDS
    seen=$state
    ((SECONDS - changed < stall_limit)) ||
      give_up "no new log line and no memory change for ${stall_limit}s"
    echo "${SECONDS}s MiB:$memory | $(tail -n 1 "$log" | tr '\r' '\n' | tail -n 1 | cut -c1-120)"
  fi
  sleep 1
done
echo "== ${SECONDS}s: healthy; MiB:$(gpu_memory | cut -d, -f2 | tr -d '\n')"
grep -E 'Model loading took|Available KV cache|GPU KV cache size' "$log" | cut -c1-200

"$python" -I "$here/ask.py" "$url" "$name" --timeout 180 &
question=$!
while kill -0 "$question" 2>/dev/null; do
  stop_if_broken
  sleep 0.5
done
wait "$question"
code=$?
stop_if_broken cards
((code == 0)) || give_up "no right answer"
echo "== PASS after ${SECONDS}s"
