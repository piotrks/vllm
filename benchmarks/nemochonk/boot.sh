#!/usr/bin/env bash
# Slice 2: load NemoChonk on the 4 cards (TP2 x PP2, no drafts), ask one question at
# temperature 0, stop the server. Needs all 4 cards empty.
# Usage: boot.sh [--then '<command>'] [--limit <seconds>] [vllm serve arguments]
#   --then   shell command to run after the right answer, while the server is up, in the
#            caller's directory, with $URL and $MODEL_NAME set; it must exit 0
#   --limit  longest time for the whole run, default 1200
# vllm serve arguments override the ones below, e.g. --no-enforce-eager.
# Exit 0: right answer (and command done), 1: wrong answer, failed command, crash, GPU
# error or timeout, 2: bad option, missing model or compiled part, 75: a card is busy or
# missing, or the port is taken.
set -uo pipefail

model=/media/piotrks/d1tb/models/NemoChonk-Nano-95B-A7B-Preview
name=nemochonk
here=$(dirname "$(realpath "$0")")
source "$here/guard.sh"
source "$here/boot_common.sh"

parse_boot_options "$@"
require_model "$model"
require_parts kernels all_reduce
boot_and_ask "$name" env -u VLLM_API_KEY \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${NEMO_GPUS:-0,3,1,2}" \
  NCCL_CUMEM_ENABLE=0 VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-20,20}" \
  VLLM_ALLREDUCE_USE_PINNED_HOST=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  VLLM_CACHE_ROOT="$cache/vllm-cache" VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$python_path" \
  "$python" -m vllm.entrypoints.cli.main serve "$model" \
  --served-model-name "$name" --host 127.0.0.1 --port "$port" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --tensor-parallel-size 2 --pipeline-parallel-size 2 \
  --distributed-executor-backend mp --moe-backend humming --enforce-eager \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 --limit-mm-per-prompt '{"image":0,"video":0}' \
  "${serve_args[@]}"
