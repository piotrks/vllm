# Sourced by the boot scripts after guard.sh: start a server, ask one question at
# temperature 0, stop the server.

port=18084
url=http://127.0.0.1:$port
limit=1200
stall_limit=240
progress_every=10
followup=""
serve_args=()
caller=$PWD

# parse_boot_options [--then '<command>'] [--limit <seconds>] [vllm serve arguments]
parse_boot_options() {
  while [[ "${1:-}" == --then || "${1:-}" == --limit ]]; do
    if [[ -z "${2:-}" ]]; then
      echo "$1 needs a value" >&2
      exit 2
    fi
    case "$1" in
      --then) followup=$2 ;;
      --limit) limit=$2 ;;
    esac
    shift 2
  done
  if [[ ! "$limit" =~ ^[1-9][0-9]*$ ]]; then
    echo "--limit needs a number of seconds, got: $limit" >&2
    exit 2
  fi
  serve_args=("$@")
}

cleanup() {
  [[ -n "$client" ]] && stop_group "$client"
  if [[ -n "$server" ]]; then
    echo "== ${SECONDS}s: stopping the server"
    stop_group "$server"
    echo "== GPU memory used after stop, MiB: $(gpu_memory | tr '\n' ' ')"
  fi
  kill "$watcher" 2>/dev/null
  rm -f "$xid"
  echo "== log: $log"
}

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

# run_watched <command...>: run it while the server and the cards are watched.
run_watched() {
  local code
  setsid "$@" &
  client=$!
  while kill -0 "$client" 2>/dev/null; do
    stop_if_broken
    sleep 0.5
  done
  wait "$client"
  code=$?
  stop_if_broken cards
  return "$code"
}

wait_until_healthy() {
  local seen="" changed=0 next=0 memory state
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
}

# boot_and_ask <served model name> <server command...>
# Exit 0: right answer (and --then command done), 1: wrong answer, failed command, crash,
# GPU error or timeout, 75: a card is busy or missing, or the port is taken.
boot_and_ask() {
  local name=$1 code late
  shift
  require_empty_cards
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "refusing to start: port $port is taken" >&2
    exit 75
  fi
  mkdir -p "$cache/logs"
  log=$cache/logs/boot-$(date +%Y%m%dT%H%M%S).log
  server=""
  client=""
  watch_kernel_log
  trap cleanup EXIT
  trap 'exit 130' INT TERM

  echo "== starting $name on $url, log $log (limit ${limit}s)"
  cd "$worktree" || exit 1
  setsid "$@" >"$log" 2>&1 &
  server=$!
  wait_until_healthy
  grep -E 'Model loading took|Available KV cache|GPU KV cache size' "$log" | cut -c1-200

  run_watched "$python" -I "$here/ask.py" "$url" "$name" --timeout 180 ||
    give_up "no right answer"
  echo "== ${SECONDS}s: right answer"
  if [[ -n "$followup" ]]; then
    echo "== running: $followup"
    run_watched env -C "$caller" URL="$url" MODEL_NAME="$name" bash -c "$followup"
    code=$?
    ((code == 0)) || give_up "the command ended with exit code $code"
  fi
  late=$(grep -F 'during inference:' "$log" | sort -u | cut -c1-300)
  [[ -z "$late" ]] || echo "== kernels compiled after the boot: $late"
  echo "== PASS after ${SECONDS}s"
}
