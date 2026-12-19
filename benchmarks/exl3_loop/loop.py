# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""SPIKE: Verify and Guard for EXL3 speed rounds on the 4-GPU rig.

  loop.py open [MINUTES]        stop idle production, arm a timer that restores it
  loop.py verify [--ref REF]    boot this code, print 1 number: median seconds an
                                agent waits per turn, with 1, 2 and 4 agents;
                                stops after 2 of 3 repeats if it cannot beat the
                                best version that passed guard (--full: never)
  loop.py guard [--ref REF]     exit 1 if answers, tool calls, quality, draft
                                acceptance or memory got worse
  loop.py trace [--agents N]    where GPU time goes, per kind of step
  loop.py guard --save          record the current code as the guard baseline
  loop.py quality CAND [BASE]   only the quality check, on recorded score files
  loop.py repeat A B            only the repeat check, on 2 score files of 1 server
  loop.py measure NAME          the same number for the server already on the port
  loop.py close                 remove the test server, restore production

--ref measures a commit instead of the working tree. Details go to stderr and
STATE/runs.jsonl; stdout carries only the verdict.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from replay import replay

ROOT = Path(__file__).resolve().parents[2]
RIG = Path.home() / "rig-config"
SPIKES = Path.home() / ".cache/rig-config/exl3-vllm"
QUALITY = Path.home() / ".cache/rig-config/exl3-quality"
STATE = Path.home() / ".cache/rig-config/exl3-loop"
LOCK = SPIKES / "window.lock"
OPENED = STATE / "window-open"
SERVER_CODE = STATE / "server-code"
BASELINE = STATE / "baseline.json"
LAST = STATE / "last-verify.json"
BEST = STATE / "best.json"
BASE_SCORES = STATE / "baseline.jsonl.gz"
REF_SCORES = QUALITY / "runs/exl3-505-det-r1.jsonl.gz"

IMAGE = "vllm-rig:v0.35.0-exl3-tiles"
IMAGE_COMMIT = "57f1b517c7"  # the image's vllm/*.py equal this commit
SITE = "/usr/local/lib/python3.14/dist-packages"
MODELS = "/media/piotrks/d1tb/models/exl3"
CHECKPOINT = Path(MODELS) / "Qwen3.8-Flash-Next-4.05bpw-vllm"
WEIGHTS = sorted(CHECKPOINT.glob("model-*.safetensors"))
TABLE = CHECKPOINT / "ngram_embedding.safetensors"
PROD, PROD_PORT, PROD_KV = "qfn-vllm", 8083, "857,694"
GATEWAY_PORT = 8094
NAME, PORT = "exl3-loop", 8098
TIMER = "exl3-loop-restore"

CHECKOUT = Path.home() / "workspace/vllm"
VENV_PYTHON = CHECKOUT / ".venv/bin/python"
TIMELINE = CHECKOUT / (
    ".claude/worktrees/serving-timeline-skill/.agents/skills/serving-timeline"
    "/scripts/rank_timeline.py"
)
TRACES = Path.home() / ".cache/vllm-docker/exl3_loop_trace"
REPLAYS = 3
MIX = {1: 0.4, 2: 0.3, 4: 0.3}  # agents at once: weight
TOKENS_PER_STEP = 2.35  # real agent traffic; fixed, so sampling luck does not count
REPEAT_DOCS = 10
REPLAY_CODE = Path(__file__).with_name("replay.py").read_bytes()
REPLAY_ID = hashlib.sha256(REPLAY_CODE).hexdigest()[:12]

MAX_KL_RISE = 0.003  # upper 95% bound; equal-quality versions reached 0.0025
MAX_REPEAT_KL = 0.001  # a deterministic server gives 0
MAX_ACCEPT_DROP = 0.2  # drafts accepted per step; unchanged code varies by 0.18
MAX_MEMORY_RISE = 450  # MiB per GPU; production has 790 free on a 4090


def say(*args):
    print(time.strftime("%H:%M:%S"), *args, file=sys.stderr, flush=True)


def run(*cmd, timeout=60, check=True, **kw):
    out = subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, **kw
    )
    if check and out.returncode:
        sys.exit(f"{cmd[0]} failed: {(out.stderr or out.stdout).strip()[-800:]}")
    return out.stdout.strip()


def git(*args):
    return run("git", "-C", ROOT, *args)


def request(method, path, body=None, port=PORT, timeout=300):
    conn = http.client.HTTPConnection("localhost", port, timeout=timeout)
    conn.request(
        method,
        path,
        json.dumps(body) if body else None,
        {"Content-Type": "application/json"},
    )
    return conn, conn.getresponse()


def healthy(port):
    try:
        return request("GET", "/health", port=port, timeout=5)[1].status == 200
    except OSError:
        return False


def wait_healthy(name, port, limit):
    end = time.time() + limit
    while time.time() < end:
        if healthy(port):
            return True
        if run("docker", "inspect", "-f", "{{.State.Running}}", name) != "true":
            return False
        time.sleep(2)
    return False


# --- code under test ---------------------------------------------------------


def changed_files(ref):
    """{path: bytes} of the vllm files that differ from the image."""
    spec = [IMAGE_COMMIT] + ([ref] if ref else [])
    names = git("diff", "--name-only", *spec, "--", "vllm").split()
    if not ref:
        names += git("ls-files", "-o", "--exclude-standard", "--", "vllm").split()
    files = {}
    for name in names:
        if not name.endswith(".py"):
            sys.exit(f"{name}: only .py files reach the server, the image is fixed")
        if ref:
            files[name] = (git("show", f"{ref}:{name}") + "\n").encode()
        elif not (ROOT / name).exists():
            sys.exit(f"{name}: deleted files cannot be overlaid")
        else:
            files[name] = (ROOT / name).read_bytes()
    return files


def code_id(files):
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + files[name] + b"\0")
    return digest.hexdigest()[:12]


# --- test server -------------------------------------------------------------


def boot(files, extra=(), tag=""):
    """Start a fresh server on the given code; settings follow production except
    for text-only input and a fixed KV size, so runs stay comparable."""
    if not OPENED.exists():
        sys.exit("no downtime window: run `loop.py open` first")
    if healthy(PROD_PORT):
        sys.exit("production is up on the GPUs, refusing to start a test server")
    SERVER_CODE.unlink(missing_ok=True)
    run("docker", "rm", "-f", NAME, check=False)
    code = code_id(files)
    tree = STATE / "code" / code
    mounts = []
    for name, data in files.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_bytes(data)
        mounts += ["-v", f"{tree / name}:{SITE}/{name}:ro"]
    gpus = run("nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader")
    rows = [line.split(", ") for line in gpus.splitlines()]
    order = [i for kind in ("3090", "4090") for i, name in rows if kind in name]
    env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(order),
        "VLLM_PP_LAYER_PARTITION": "25,23",
        "VLLM_ALLREDUCE_USE_PINNED_HOST": 1,
        "VLLM_SERVER_DEV_MODE": 1,
        "VLLM_NO_USAGE_STATS": 1,
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": 0,
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": 128,
        "NCCL_CUMEM_ENABLE": 0,
        "HF_HUB_OFFLINE": 1,
        "TRANSFORMERS_OFFLINE": 1,
        "OMP_NUM_THREADS": 1,
        "TRITON_CACHE_DIR": "/root/.cache/triton",
    }
    offload = "vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py"
    overlay = RIG / "serve/overlays/qfn_vllm/offload_config.py"
    start = time.time()
    read_files(WEIGHTS)  # the loader reads a cold disk far slower
    run(
        *("docker", "run", "-d", "--name", NAME, "--init", "--gpus", "all"),
        *(a for k, v in env.items() for a in ("-e", f"{k}={v}")),
        *("--ipc=host", "--shm-size", "16g", *mounts),
        *("-v", f"{overlay}:{SITE}/{offload}:ro"),
        *("-v", f"{Path.home()}/.cache/vllm-docker:/root/.cache"),
        *("-v", f"{MODELS}:/models:ro", "-v", f"{MODELS}:{MODELS}:ro"),
        *("-p", f"127.0.0.1:{PORT}:8000", IMAGE),
        "/models/Qwen3.8-Flash-Next-4.05bpw-vllm",
        *("--served-model-name", "qfn", "--quantization", "exl3"),
        *("--dtype", "bfloat16", "--tensor-parallel-size", 2),
        *("--pipeline-parallel-size", 2, "--enable-expert-parallel"),
        *("--distributed-executor-backend", "mp", "--max-model-len", 262144),
        *("--max-num-seqs", 5, "--watermark", 0.08),
        *("--max-num-batched-tokens", 2048, "--enable-chunked-prefill"),
        *("--gpu-memory-utilization", 0.946, "--kv-cache-dtype", "fp8_e4m3"),
        *("--language-model-only", "--enable-prefix-caching"),
        *("--prefix-match-unit", 64, "--enable-mamba-shared-prefix-checkpoint"),
        *("--enable-prompt-tokens-details", "--no-enable-extensible-kv-cache"),
        *("--long-prefill-token-threshold", 1024, "--kv-offloading-size", 42),
        "--engram-config",
        '{"disk_offload":true,"disk_offload_reader":"buffered"}',
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":2,'
        '"draft_lm_head_quantization":"nvfp4","use_local_argmax_reduction":true}',
        "--compilation-config",
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        *("--async-scheduling", "--reasoning-parser", "qwen3"),
        *("--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"),
        *("--num-gpu-blocks-override", 129),
        *extra,
    )
    if not wait_healthy(NAME, PORT, 420):
        log = STATE / f"failed-{code}.log"
        with log.open("w") as f:
            subprocess.run(["docker", "logs", NAME], stdout=f, stderr=f)
        run("docker", "rm", "-f", NAME, check=False)
        sys.exit(f"server did not start, log: {log}")
    say(f"server up in {time.time() - start:.0f} s, code {code}", *files)
    if not warm_table():
        sys.exit("n-gram table does not stay in RAM, timings would be wrong")
    replay(PORT, "warm-up", turns=2, seed=900)
    SERVER_CODE.write_text(code + tag)


def read_files(files):
    """Read files into RAM. The model disk drops from 3 GB/s to 65 MB/s after a long
    read and recovers within 20 s of rest, so rest it whenever it turns slow."""
    part = bytearray(256 << 20)
    for path in files:
        with path.open("rb", buffering=0) as f:
            start = time.time()
            while f.readinto(part):
                if time.time() - start > 1:
                    say(f"{path.name}: disk is slow, resting it for 20 s")
                    time.sleep(20)
                start = time.time()


def warm_table():
    """Load the n-gram table into RAM: decode stalls on every part left on disk.
    Freshly read weight files compete for the RAM, so 1 pass can fall short."""
    for _ in range(8):
        for path in WEIGHTS:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        read_files([TABLE])
        cached = int(run("fincore", "-b", "-n", "-o", "RES", TABLE))
        share = cached / TABLE.stat().st_size
        say(f"n-gram table: {share:.0%} in RAM")
        if share > 0.97:
            break
    return share > 0.7  # 77% gave steady timings, 39% did not


def record(kind, files, ref, **values):
    row = {"at": time.strftime("%F %T"), "kind": kind, "code": code_id(files)}
    row |= {"replay": REPLAY_ID}
    row |= {"commit": git("rev-parse", "--short", ref or "HEAD"), **values}
    with (STATE / "runs.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    say(json.dumps(row))


# --- measurements ------------------------------------------------------------


def agent_work(replays=REPLAYS, best=0):
    """Median seconds an agent waits per turn, weighted over 1, 2 and 4 agents.
    Stops once most repeats are no better than `best`: the median cannot win then."""
    values, samples = [], []
    for i in range(replays):
        turn_s = {}
        for agents in MIX:
            t = replay(PORT, f"replay-{i}-{agents}", agents, turns=4)
            step = t["decode_s"] / t["steps"]
            seconds = t["wait_s"] + step * t["out"] / TOKENS_PER_STEP
            turn_s[agents] = round(seconds / t["turns"], 3)
            samples.append({"agents": agents} | {k: round(v, 2) for k, v in t.items()})
        values.append(round(sum(MIX[a] * s for a, s in turn_s.items()), 3))
        say("agent seconds per turn", values[-1], "by agents", turn_s)
        if best and sum(v >= best for v in values) > replays / 2:
            break
    return statistics.median(values), values, samples


def accepted_per_step():
    text = request("GET", "/metrics")[1].read().decode()
    accepted, drafts = (
        sum(
            map(float, re.findall(rf"^vllm:spec_decode_{k}\{{.*\}} (\S+)$", text, re.M))
        )
        for k in ("num_accepted_tokens_total", "num_drafts_total")
    )
    return accepted / drafts


def usual_accepted(code):
    """Mean over the recorded servers of this code: 1 server alone is off by 0.1.
    Runs of another version of the replay do not count."""
    rows = map(json.loads, (STATE / "runs.jsonl").read_text().splitlines())
    rows = [r for r in rows if r["code"] == code and r.get("replay") == REPLAY_ID]
    values = {r["accept"] for r in rows if r.get("accept")}
    return statistics.mean(values)


def wrong_tool_calls():
    """4 requests that need 1 exact tool call each."""

    def tool(name, *params):
        props = {p: {"type": "string"} for p in params}
        schema = {"type": "object", "properties": props, "required": list(params)}
        return {"type": "function", "function": {"name": name, "parameters": schema}}

    tools = [
        tool("read_file", "path"),
        tool("run_command", "command"),
        tool("create_file", "path", "text"),
        tool("search_code", "pattern", "directory"),
    ]
    cases = [
        ("Read the file src/app/main.py.", "read_file", {"path": "src/app/main.py"}),
        (
            "Run exactly: git status --short",
            "run_command",
            {"command": "git status --short"},
        ),
        (
            "Create the new file notes.txt with exactly this text: hello world",
            "create_file",
            {"path": "notes.txt", "text": "hello world"},
        ),
        (
            "Search for the pattern TODO in the directory lib.",
            "search_code",
            {"pattern": "TODO", "directory": "lib"},
        ),
    ]
    wrong = 0
    for text, name, args in cases:
        body = {"model": "qfn", "messages": [{"role": "user", "content": text}]}
        body |= {"tools": tools, "max_tokens": 2000, "temperature": 0}
        reply = json.loads(request("POST", "/v1/chat/completions", body)[1].read())
        calls = reply["choices"][0]["message"].get("tool_calls") or []
        got = [
            (c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in calls
        ]
        if got != [(name, args)]:
            say("wrong tool call", got)
            wrong += 1
    return wrong


def wrong_recalls():
    """Questions in 4 growing chats that reuse cache; cut-off answers do not count."""
    url = f"http://localhost:{PORT}"
    out = run(
        *("python3", RIG / "bench/profile/turns.py", url, 4, 3, 24, 2000, 4),
        timeout=300,
    )
    say(out.splitlines()[-1].strip())
    return int(re.search(r"other misses (\d+)", out)[1])


def gpu_memory():
    out = run("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
    return [int(x) for x in out.split()]


def score(out, *args):
    out.unlink(missing_ok=True)
    tool = ("python3", "-I", QUALITY / "logprobs.py", "--model", "qfn")
    url = ("--base-url", f"http://localhost:{PORT}")
    run(*tool, *url, "--out", out, *args, timeout=400)
    return out


# --- quality -----------------------------------------------------------------


def compare_tools():
    sys.path.insert(0, str(QUALITY))
    import compare

    return compare


def token_kl(ref, cand):
    cmp = compare_tools()
    return {
        d: [cmp.kl_topk(r, q) for r, q in zip(ref[d]["top"], cand[d]["top"])]
        for d in sorted(set(ref) & set(cand))
    }


def quality(cand_path, base_path):
    """Rise of KL to the 5.05 bpw reference, candidate minus baseline."""
    cmp = compare_tools()
    ref, base, cand = map(cmp.load, (REF_SCORES, base_path, cand_path))
    if not set(ref) == set(base) == set(cand):
        sys.exit("score files cover different documents")
    cmp.check_aligned({"ref": ref, "base": base, "cand": cand}, sorted(ref))
    old, new = token_kl(ref, base), token_kl(ref, cand)
    rises = [(sum(new[d]) - sum(old[d]), len(new[d])) for d in new]
    mean, low, high = cmp.boot_ci(rises)
    return check(
        "quality: KL rise vs baseline, upper 95%",
        high,
        MAX_KL_RISE,
        f"mean {mean:+.5f} [{low:+.5f}, {high:+.5f}]",
    )


def repeatable(a_path, b_path):
    kls = token_kl(*map(compare_tools().load, (a_path, b_path)))
    if not kls:
        sys.exit("no shared documents")
    tokens = [k for doc in kls.values() for k in doc]
    return check("repeat: KL of 2 runs", statistics.mean(tokens), MAX_REPEAT_KL)


def check(name, value, limit, note=""):
    ok = value <= limit
    print(f"{'PASS' if ok else 'FAIL'} {name}: {value:.5g} (limit {limit:.5g}) {note}")
    return ok


# --- commands ----------------------------------------------------------------


def verify(ref, full):
    files = changed_files(ref)
    boot(files)
    early = BEST.exists() and not (full or ref)
    best = json.loads(BEST.read_text())["agent_s"] if early else 0
    value, values, samples = agent_work(best=best)
    LAST.write_text(json.dumps({"code": code_id(files), "agent_s": value}))
    accept = accepted_per_step()
    record("verify", files, ref, agent_s=values, accept=accept, replays=samples)
    print(f"{value:.3f}")


def trace(ref, agents):
    """Timeline of every GPU rank while agents join each other, all starting cold.
    The profiler slows steps, so this server is never used for verify or guard.
    1 recording per boot: a second one crashed the workers."""
    files = changed_files(ref)
    options = {
        "profiler": "torch",
        "torch_profiler_dir": "/root/.cache/exl3_loop_trace",
        "torch_profiler_with_stack": "false",
        "torch_profiler_dump_cuda_time_total": "false",
        "ignore_frontend": "true",
    }
    boot(files, [f"--profiler-config.{k}={v}" for k, v in options.items()], "-traced")
    prefix = f"{time.strftime('%y%m%d-%H%M%S')}-{agents}"
    request("POST", "/start_profile", {"profile_prefix": prefix})
    replay(PORT, f"trace-{prefix}", agents, turns=1)
    request("POST", "/stop_profile", {})
    links = STATE / "traces" / prefix
    links.mkdir(parents=True)
    for path in TRACES.glob(f"{prefix}*.json.gz"):
        (links / path.name).symlink_to(path)
    report = links / "timeline.txt"
    report.write_text(run(VENV_PYTHON, TIMELINE, links, "--mermaid", timeout=400))
    say(report)


def measure(name):
    """The verify number of a server someone else started on PORT, e.g. AutoRound."""
    replay(PORT, "warm-up", turns=2, seed=900)
    value, values, samples = agent_work()
    record(name, {}, None, agent_s=values, replays=samples)
    print(f"{value:.3f}")


def guard(ref, save):
    files = changed_files(ref)
    code = code_id(files)
    if not (SERVER_CODE.exists() and SERVER_CODE.read_text() == code and healthy(PORT)):
        boot(files)
        agent_work(1)  # same memory peak and kind of drafts as after verify
    accept = accepted_per_step()
    answers = run(
        "python3", RIG / "bench/profile/ask.py", f"http://localhost:{PORT}", timeout=300
    )
    if "correct 4/4" not in answers:
        say(answers)
    tool_calls, recalls = wrong_tool_calls(), wrong_recalls()
    memory = gpu_memory()  # before scoring, which needs more than real traffic
    scores = score(STATE / f"scores-{code}.jsonl.gz")
    again = score(STATE / f"again-{code}.jsonl.gz", "--limit", REPEAT_DOCS)
    logs = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True)
    oom = len(re.findall("out of memory", logs.stdout + logs.stderr, re.I))
    record("guard", files, ref, accept=accept, memory=memory, oom=oom)
    if save:
        BASE_SCORES.write_bytes(scores.read_bytes())
        base = {"code": code, "memory": memory}
        BASELINE.write_text(json.dumps(base))
    base = json.loads(BASELINE.read_text())
    rise = max(m - b for m, b in zip(memory, base["memory"]))
    results = [
        check("answers: wrong of 4", 0 if "correct 4/4" in answers else 1, 0),
        check("out-of-memory lines", oom, 0),
        check("tool calls: wrong of 4", tool_calls, 0),
        check("recall in long chats: wrong of 12", recalls, 0),
        check(
            "accepted drafts per step, drop",
            usual_accepted(base["code"]) - accept,
            MAX_ACCEPT_DROP,
        ),
        check("GPU memory rise MiB", rise, MAX_MEMORY_RISE),
        repeatable(scores, again),
        quality(scores, BASE_SCORES),
    ]
    if all(results) and not ref:
        keep_best(code, save)
    return all(results)


def is_faster(last):
    return last["agent_s"] < json.loads(BEST.read_text())["agent_s"]


def keep_best(code, reset):
    """The time later verify runs must beat, taken from versions that pass guard."""
    last = json.loads(LAST.read_text()) if LAST.exists() else {}
    if last.get("code") != code:
        return
    if reset or not BEST.exists() or is_faster(last):
        BEST.write_text(json.dumps(last))


def prod_requests():
    conn, resp = request("GET", "/metrics", port=PROD_PORT, timeout=5)
    pattern = r"^vllm:num_requests_(?:running|waiting)\{.*\} (\S+)$"
    return sum(map(float, re.findall(pattern, resp.read().decode(), re.M)))


def open_window(minutes):
    if not healthy(PROD_PORT):
        sys.exit("production is not healthy, not touching it")
    try:
        LOCK.mkdir()
    except FileExistsError:
        sys.exit(f"another window holds {LOCK}")
    for _ in range(60):
        if prod_requests() == 0 and not time.sleep(5) and prod_requests() == 0:
            break
        time.sleep(5)
    else:
        LOCK.rmdir()
        sys.exit("production stayed busy for 10 min, not touched")
    OPENED.write_text(time.strftime("%F %T"))
    run(
        *("systemd-run", "--user", f"--unit={TIMER}", f"--on-active={minutes}min"),
        *(sys.executable, Path(__file__).resolve(), "close"),
    )
    run("docker", "stop", PROD, timeout=120)
    say(f"production stopped; restored by `close` or the timer in {minutes} min")


def close_window():
    if not OPENED.exists():
        sys.exit("no window of this loop is open")
    run("docker", "rm", "-f", NAME, check=False)
    SERVER_CODE.unlink(missing_ok=True)
    run("docker", "start", PROD)
    if not wait_healthy(PROD, PROD_PORT, 600):
        sys.exit(f"PRODUCTION DID NOT START: docker logs {PROD}")
    logs = subprocess.run(["docker", "logs", PROD], capture_output=True, text=True)
    sizes = re.findall(r"GPU KV cache size: ([\d,]+)", logs.stdout + logs.stderr)
    url = f"http://localhost:{PROD_PORT}"
    answers = run("python3", RIG / "bench/profile/ask.py", url, timeout=300)
    warm_table()
    gateway = request("GET", "/health/liveliness", port=GATEWAY_PORT)[1].status
    state = f"KV {sizes[-1:]}, gateway {gateway}, {answers.splitlines()[-1].strip()}"
    if sizes[-1:] != [PROD_KV] or gateway != 200 or "correct 4/4" not in answers:
        sys.exit(f"PRODUCTION CHECK FAILED, lock kept: {state}")
    LOCK.rmdir()
    OPENED.unlink()
    say(f"production restored: {state}")
    run("systemctl", "--user", "stop", f"{TIMER}.timer", check=False)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("open").add_argument("minutes", type=int, nargs="?", default=90)
    sub.add_parser("close")
    sub.add_parser("measure").add_argument("name")
    for name in ("verify", "guard", "trace"):
        sub.add_parser(name).add_argument("--ref")
    sub.choices["trace"].add_argument("--agents", type=int, default=4)
    sub.choices["verify"].add_argument("--full", action="store_true")
    sub.choices["guard"].add_argument("--save", action="store_true")
    offline = sub.add_parser("quality")
    offline.add_argument("cand")
    offline.add_argument("base", nargs="?", default=BASE_SCORES)
    pair = sub.add_parser("repeat")
    pair.add_argument("a")
    pair.add_argument("b")
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    os.environ.pop("DOCKER_CONTEXT", None)
    if args.cmd == "open":
        open_window(args.minutes)
    elif args.cmd == "close":
        close_window()
    elif args.cmd == "measure":
        measure(args.name)
    elif args.cmd == "verify":
        verify(args.ref, args.full)
    elif args.cmd == "trace":
        trace(args.ref, args.agents)
    elif args.cmd == "guard":
        sys.exit(not guard(args.ref, args.save))
    elif args.cmd == "quality":
        sys.exit(not quality(args.cand, args.base))
    else:
        sys.exit(not repeatable(args.a, args.b))


if __name__ == "__main__":
    main()
