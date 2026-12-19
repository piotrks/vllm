# Sourced by the NemoChonk scripts: GPU safety checks and the shared environment.

worktree=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
compiled=/home/piotrks/workspace/vllm
python=$compiled/.venv/bin/python
cache=$HOME/.cache/vllm-nemochonk
python_path=$worktree:$cache/site:$cache/build
max_used_mib=1024

gpu_memory() {
  timeout 10 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
}

require_empty_cards() {
  local memory index used
  memory=$(gpu_memory) || {
    echo "nvidia-smi failed: $memory" >&2
    exit 75
  }
  if [[ $(wc -l <<<"$memory") -ne 4 ]]; then
    echo "expected 4 cards, found: $memory" >&2
    exit 75
  fi
  while IFS=', ' read -r index used; do
    if ((used > max_used_mib)); then
      echo "refusing to start: GPU $index has $used MiB in use" >&2
      exit 75
    fi
  done <<<"$memory"
}

# Sets $xid (file that fills on a GPU error) and $watcher (process to stop at exit).
watch_kernel_log() {
  xid=$(mktemp)
  journalctl -kf -n0 -o cat \
    > >(grep --line-buffered -E 'NVRM: Xid|fallen off the bus' >"$xid") &
  watcher=$!
}

gpu_error() {
  if [[ -s "$xid" ]]; then
    echo "== STOP: the kernel log reports a GPU error"
    cat "$xid"
  elif [[ "${1:-}" == cards && $(timeout 10 nvidia-smi -L | grep -c '^GPU') -ne 4 ]]
  then
    echo "== STOP: a card disappeared"
  else
    return 1
  fi
}

# The compiled parts are git-ignored: ours from $cache/build, the rest from the main checkout.
link_compiled_kernels() {
  local source
  for source in "$compiled"/vllm/*.abi3.so "$cache"/build/*.abi3.so; do
    [[ -e "$source" ]] && ln -sfn "$source" "$worktree/vllm/"
  done
  ln -sfn "$compiled"/vllm/vllm_flash_attn/*.abi3.so "$worktree/vllm/vllm_flash_attn/"
}

# require_parts <part...>: exit 2 unless these compiled parts (check_parts.py) load.
require_parts() {
  link_compiled_kernels
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$python_path timeout 60 "$python" \
    "$worktree/benchmarks/nemochonk/check_parts.py" "$@" && return
  echo "refusing to start: a compiled part is missing, see above; ours are in $cache/build" >&2
  exit 2
}

# require_model <folder>: exit 2 unless it has weights and no broken link.
require_model() {
  local broken
  if ! compgen -G "$1/*.safetensors" >/dev/null; then
    echo "refusing to start: no model weights in $1" >&2
    exit 2
  fi
  broken=$(find -L "$1" -maxdepth 1 -type l)
  if [[ -n "$broken" ]]; then
    echo "refusing to start: broken model links: $broken" >&2
    exit 2
  fi
}

# stop_group <pid>: ask the whole process group to stop, then force it.
stop_group() {
  local _
  kill -TERM -- "-$1" 2>/dev/null || return 0
  for _ in {1..20}; do
    kill -0 -- "-$1" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL -- "-$1" 2>/dev/null
}
