#!/usr/bin/env bash
# Load a qfn quant on the 4 cards with the live flags (serve_qfn_vllm.sh in rig-config),
# ask one question at temperature 0, stop the server. Needs all 4 cards empty.
# Usage: boot_qfn.sh [--check] <autoround|exl3> [--then '<command>'] [--limit <seconds>]
#                    [vllm serve arguments]
#   --check  only check the model folder, the compiled parts and the arguments; no GPU
#   --then, --limit, the arguments after them and exit codes 0, 1, 75: as in boot.sh
# QFN_GPUS and VLLM_PP_LAYER_PARTITION change the card order and the layer split.
# Exit 2: bad option or quant name, missing model file or compiled part.
set -uo pipefail

models=${QFN_MODELS:-/media/piotrks/d1tb/models}
name=qfn
here=$(dirname "$(realpath "$0")")
source "$here/guard.sh"
source "$here/boot_common.sh"

check_only=0
if [[ "${1:-}" == --check ]]; then
  check_only=1
  shift
fi
parts=(kernels image_attention all_reduce table_reader)
case "${1:-}" in
  autoround)
    model=$models/hf/Qwen3.8-Flash-Next-W4A16-Attn8-FP8PLE
    method=inc
    layers=24,24
    ;;
  exl3)
    model=$models/exl3/Qwen3.8-Flash-Next-4.05bpw-vllm-vision
    method=exl3
    layers=25,23
    parts+=(exl3_kernels)
    ;;
  *)
    echo "the quant must be autoround or exl3, got: ${1:-nothing}" >&2
    exit 2
    ;;
esac
shift
parse_boot_options "$@"
require_model "$model"
require_parts "${parts[@]}"

environment=(
  env -u VLLM_API_KEY
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${QFN_GPUS:-0,3,1,2}"
  NCCL_CUMEM_ENABLE=0 VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-$layers}"
  VLLM_ALLREDUCE_USE_PINNED_HOST=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
  VLLM_CACHE_ROOT="$cache/vllm-cache" VLLM_NO_USAGE_STATS=1
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH="$python_path"
)
serve=(
  serve "$model"
  --served-model-name "$name" --host 127.0.0.1 --port "$port"
  --quantization "$method" --dtype bfloat16
  --tensor-parallel-size 2 --pipeline-parallel-size 2 --enable-expert-parallel
  --distributed-executor-backend mp
  --max-model-len 262144 --max-num-seqs 5 --watermark 0.08
  --max-num-batched-tokens 2048 --enable-chunked-prefill
  --long-prefill-token-threshold 1024
  --gpu-memory-utilization 0.946 --kv-cache-dtype fp8_e4m3
  --no-enable-extensible-kv-cache --kv-offloading-size 42
  --limit-mm-per-prompt '{"image":8,"video":0}'
  --enable-prefix-caching --prefix-match-unit 64
  --enable-mamba-shared-prefix-checkpoint --enable-prompt-tokens-details
  --engram-config '{"disk_offload":true,"disk_offload_reader":"buffered"}'
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_lm_head_quantization":"nvfp4","use_local_argmax_reduction":true}'
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --async-scheduling
  --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0}'
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  "${serve_args[@]}"
)
if ((check_only)); then
  "${environment[@]}" CUDA_VISIBLE_DEVICES= "$python" "$here/check_args.py" \
    "${serve[@]}" || exit 2
  printf '%q ' "${environment[@]}" "$python" -m vllm.entrypoints.cli.main "${serve[@]}"
  echo
  exit 0
fi
boot_and_ask "$name" "${environment[@]}" \
  "$python" -m vllm.entrypoints.cli.main "${serve[@]}"
