---
name: serving-timeline
description: "Find what limits vLLM serving speed by drawing a timeline: what every GPU rank does, when, for how long and how often, over several engine steps and every request phase. Use when serving is slower than expected, when choosing what to optimize next, when comparing two setups step by step, or when GPUs wait on each other (TP/PP), on the CPU, or on KV transfers. Not for timing one kernel (kernel-microbenchmark) or one forward pass (model-microbenchmark)."
---

# Serving Timeline

A table of kernel totals shows what is big. Only a **timeline** shows who waits
for whom, and speeding up work that nobody waits for changes nothing.

Label every number you report: **measured** (name the trace and the number of
steps), **estimated**, or **unknown**.

## 1. Weight the phases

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

## 2. Capture each phase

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

Done when each phase has one trace per rank and a step time without the profiler.

## 3. Draw the timeline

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

## 4. Read it

- The rank with the most busy time per step sets the **pace**. Waiting on other
  ranks is usually an echo of it, so start there. When pipeline stages are within a
  few percent of each other, look first for a cost that all of them share.
- Input that is ready before the GPU is free, but prepared only once it is free:
  overlap the preparation.
- Many launches of a few microseconds each: the fixed cost per launch dominates,
  so merge them.
- Pace rank idle: look at what the CPU does in that gap.
- A faster pace rank helps only until the next rank sets the pace. Name that rank
  and the gain at which it takes over.
- With speculative decoding, tokens/s = accepted tokens per step / step time.
  Compare the two separately, since acceptance varies between runs.

## 5. Measure the ceiling before building

A gap in a trace is an upper bound, often a loose one. Fake the fix in a
throwaway patch: reuse stale data, skip the transfer, return a constant. Wrong
output is fine here, but keep the shapes and the number of generated tokens.

Run it without the profiler, alternating with the unchanged build (A B B A), and
compare median step times. A difference smaller than the spread between runs of
the same build is unresolved.

Done when each candidate has a measured ceiling. Without access to the GPUs, mark it
not measured and describe the patch that would measure it.

## Report

1. A timeline of one loop, one lane per rank (Mermaid `gantt` or plain text).
2. The parts of one batch, with their sum against the loop time.
3. Time and launches per step by kernel type, for the pace rank.
4. Candidates ranked by measured ceiling x phase weight.
5. Phases left out, and the claims that are only estimated.
