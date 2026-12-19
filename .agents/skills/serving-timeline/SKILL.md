---
name: serving-timeline
description: "Find what limits vLLM serving speed by drawing a timeline: what every GPU rank does, when, for how long and how often, over several engine steps and every request phase. Use when serving is slower than expected, when choosing what to optimize next, when comparing two setups step by step, when long prompts or lost prefix cache delay the first token, or when GPUs wait on each other (TP/PP), on the CPU, or on KV transfers. Also maps where weights, KV cache and lookup tables live (VRAM, RAM, NVMe), to fit a bigger model or longer context. Not for timing one kernel (kernel-microbenchmark) or one forward pass (model-microbenchmark)."
---

# Serving Timeline

A table of kernel totals shows what is big. Only a **timeline** shows who waits
for whom, and speeding up work that nobody waits for changes nothing.

Time is one half of the map, place is the other. To fit a bigger model or a longer
context, or when a wait leads to RAM or disk, follow [placement.md](placement.md): it
sizes every data object, down to the tensors and experts on each rank, names its tier
and prices a move. If fitting is the only
question, start there.

Label every number you report: **measured** (name the trace and the number of
steps), **estimated**, or **unknown**.

## 1. Map the full cycle

A GPU trace covers one hop of a request. Give every hop a time and a source, or
mark it **unseen**:

| hop | source | what hides there |
|---|---|---|
| client and network | the client's own clock | thinking tokens counted but not timed |
| API server: render, tokenize, detokenize, stream | the AsyncLLM CPU trace | one busy CPU core |
| scheduler (EngineCore process) | not in any torch trace: Nsight Systems with `VLLM_NVTX_SCOPES_FOR_PROFILING=1`, a CPU sampler such as py-spy, or call times for `stage_map.py --cpu` | gaps that look like GPU idle |
| queue | `vllm:request_queue_time_seconds`, `vllm:num_requests_waiting_by_reason` | waiting for KV, not for compute |
| KV lookup, load, store | bytes and seconds in the KV connector's metrics | stores nobody reads back, competition for PCIe |
| GPU ranks | sections 3 to 5 | waits that look like work |
| worker CPU and disk | runtime calls in the worker trace; page faults and disk reads of the host | a blocking sync, weights or tables read from disk |

Then **reconcile**: over the same seconds, the client's tokens must match the change
in `vllm:generation_tokens`, and tokens/s must match engine steps/s x running
requests per step x tokens per request and step. Time from request start to last
token, and read every field that streams text, reasoning included. Find the cause
of a mismatch before you optimize anything.

Record what the numbers depend on: KV cache size, GPU memory reserved but not
allocated, GPU clocks and power limits, free host RAM, how much of each file read
while serving is in the page cache (`scripts/placement_map.py`), other load. Two
setups are comparable only when these match or the difference is stated.

Done when every hop has a time or the word unseen, and the totals reconcile.

## 2. Weight the phases

Steady decode is only one phase. List every phase a request can pass through in
this deployment: queue, prefix cache lookup, KV reload from an external tier,
prefill alone, prefill mixed into running decodes, decode, KV spill, preemption.

Weight each by real traffic, count x wall time, from the change in `/metrics`
counters over a representative period. Useful ones: the sums of
`vllm:request_{queue,prefill,decode}_time_seconds`, `vllm:prefix_cache_*`,
`vllm:external_prefix_cache_*`, `vllm:num_preemptions`, plus those of the KV
connector in use. Summed request seconds overlap between concurrent requests, so
they rank phases; they are not engine time.

A phase that is rare can still stall every other request. Rank it by the time it
costs them too.

Done when every phase has a weight or is marked unknown, and you have named the
ones the timeline will leave out.

## 3. Capture each phase

Use the torch profiler through `/start_profile` as described in
`docs/contributing/profiling.md`.

- Hold one phase steady per session: fixed concurrency, fixed prompt and output
  lengths, `ignore_eos`. Use a separate trace directory for each session.
- Reach that state first, then skip more steps with `delay_iterations` and
  collect 50-300 with `max_iterations`.
- Set `with_stack` and `record_shapes` to false for timing. Turn them on in a
  second session if you need to find the code behind a kernel.
- Run the same load without the profiler and note its step time. The profiler
  stretches CPU work, and so the gaps, more than GPU work.

A trace holds a few seconds of steady load, so it misses rare stalls and the moments
between phases. Run the real mix for minutes with `--enable-logging-iteration-details`
and without the profiler: it logs the requests and tokens of every iteration, with
its GPU time where available. Report median, p95 and the slowest iterations. A
stall that returns needs its own capture.

Done when each phase has one trace per rank, a step time without the profiler, and
the slowest iterations of a long run are explained or listed as unexplained.

## 4. Draw the timeline

```bash
python .agents/skills/serving-timeline/scripts/rank_timeline.py <trace_dir> --mermaid
```

Use vLLM's Python environment. Parsing takes several GB of RAM and seconds of CPU
per trace, enough to disturb a server on the same host, so never parse during a
measurement.

It puts all ranks on one clock and splits each rank's step into three parts:

- **busy**: a kernel does work.
- **blocked**: only kernels that wait for a peer run. NCCL receive and broadcast
  kernels spin, so GPU utilization and the profiler's totals count them as work.
- **idle**: nothing runs. The CPU, the scheduler or a transfer is late.

Below that split it prints the step interval per batch mix (decode, prefill, mixed)
with the slowest steps, the longest CPU calls into CUDA on the thread that runs the
steps, and the copies between host and GPU. A synchronize call with a high time per
step means the CPU waits for the GPU there: find the caller with `with_stack`.

To **map** one phase with every kernel and the CPU beside the ranks, in tables made
for an agent to read:

```bash
python .agents/skills/serving-timeline/scripts/stage_map.py <trace_dir> --out <dir>
```

It needs one trace per rank in the directory. Read the output top down and stop when
you have the answer:

1. **Ranks**: work + wait + idle per batch. The most work sets the pace.
2. **Who works while who waits**: each combination of rank states and its time. A row
   with one stage working and the rest waiting is serial time: shorten that work or
   overlap it. A row of idle ranks points at the CPU.
3. **Timeline**: the same states in order, for following one batch.
4. **Kernels**, then **CPU functions**: what fills the state you picked.

`<dir>` keeps the tables in `map.md` and the details in `.tsv` files. Grep those by
kernel id (`k12`), rank (`r2`) or step (`s75`) instead of loading them whole.

`--cpu <dir>` adds the CPU, scheduler included, from call times you record; the
script's docstring gives the format. `--label 0="GPU0 3090"` names a rank.

Check the `--wait` pattern against the kernel names in your trace. Any all-reduce,
NCCL or not, counts as busy although it includes waiting for the slowest rank.
Ranks on different hosts do not share a clock: align them on a send and its
matching receive.

Each kernel belongs to the step that launched it, so step N is the same batch on
every rank. "Forward" is the model; "after forward" is sampling and drafting.

Then follow **one batch** across the ranks until the same requests run again, over
at least two loops (raise `--show` if needed), and write down each part: start,
end, duration, launches. With B batches in flight under pipeline parallelism, the
batch of step N returns at step N + B, so one loop spans B steps. The time a batch
is ready while its GPU still runs another one is **queued**; count it as a part.

Done when the parts of one batch add up to its loop time, measured from its start on
the first rank to its next start there. If they do not, a part is missing.

### A new prompt

A prompt is not a loop: it passes once, in chunks of at most
`--max-num-batched-tokens`. Follow **one prompt** from arrival to its first token.

Capture it 3 ways at the same uncached length: alone, joining running decodes, and
returning from the prefix cache or KV tier. Use fresh text each time and check the
request's cached token count, or a cache hit passes for a fast prefill. Repeat at a
second length: time per token that grows with length points at attention or KV work.
Set `max_iterations` high enough to hold every chunk, or state which chunks you saw.

Write down both sides:

- **The prompt**: queue, KV lookup and load, first chunk start to last chunk end,
  sampling, first token at the client. Count the wall time of the chunks once:
  under pipeline parallelism they can overlap. List chunks x tokens per chunk, and
  the kernels of one chunk, which differ from those of a decode step.
- **The other requests**: their tokens/s and step time before, during and after.
  Cost to others = tokens/s lost x duration. A smaller chunk shortens their stall and
  can lengthen the prompt's own wait, so report the two together.

Done when the prompt's parts add up to its time to first token, and the cost to the
other requests has a number.

### The prefix cache

Chat and agent traffic resends its whole history every turn, so a cache miss turns a
short prefill into a full one. Follow **one conversation** over several turns, and
give every prompt token a source: GPU cache, external tier, or computed
(`vllm:prompt_tokens_by_source`, `vllm:prompt_tokens_cached_by_source`; per request,
the cached token count in `usage` with `--enable-prompt-tokens-details`).

Tokens computed beyond the new text of the turn are **lost cache**. Find the cause
by comparing the prompt with the previous turn's, token by token:

- The texts differ before the cached part should end: the client or chat template
  changed the prefix. More cache does not help.
- The texts match: the blocks were evicted, never stored, or cut off at a block
  boundary. `--kv-cache-metrics` shows how long blocks live and sit idle before
  eviction; compare that with the pause between turns.

For an external tier, set bytes stored against bytes loaded back, and time a load
against computing the same tokens. Then fill the GPU cache and the tier in turn and
repeat the returning prompt: the first step up in time to first token is where that
tier ends. Check whether stores slow the running decodes.

Done when every lost token of the conversation has a cause, and each tier has a
size, a return time and a share of its stored bytes that was read back.

## 5. Read it

- The rank with the most busy time per step sets the **pace**. Waiting on other
  ranks is usually an echo of it, so start there. When pipeline stages are within a
  few percent of each other, look first for a cost that all of them share.
- Input that is ready before the GPU is free, but prepared only once it is free:
  overlap the preparation.
- Many launches of a few microseconds each: the fixed cost per launch dominates,
  so merge them.
- Pace rank idle: look at what the CPU does in that gap. Idle just before a
  host-to-GPU copy means the data came late: check its tier in `placement.md`.
- A faster pace rank helps only until the next rank sets the pace. Name that rank
  and the gain at which it takes over.
- With speculative decoding, tokens/s = accepted tokens per step / step time.
  Compare the two separately, since acceptance varies between runs.

## 6. Measure the ceiling before building

A gap in a trace is an upper bound, often a loose one. Fake the fix in a
throwaway patch: reuse stale data, skip the transfer, return a constant. Wrong
output is fine here, but keep the shapes and the number of generated tokens.

Run it without the profiler, alternating with the unchanged build (A B B A), and
compare median step times. A difference smaller than the spread between runs of
the same build is unresolved.

Done when each candidate has a measured ceiling. Without access to the GPUs, mark it
not measured and describe the patch that would measure it.

## Report

1. A timeline of one loop: the state table of `stage_map.py`, or a Mermaid `gantt` for
   people.
2. The parts of one batch against its loop time, and of one new prompt against its
   time to first token, with the cost to other requests.
   Prompt tokens by source, and lost cache by cause.
3. Time and launches per step by kernel type, for the pace rank.
4. Candidates ranked by measured ceiling x phase weight.
5. The hop table, with unseen hops, phases left out, and claims that are only
   estimated.
