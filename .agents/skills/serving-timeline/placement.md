# Placement map

The timeline shows when data moves. This map shows **where every byte lives**, how
often it is read, and what a move would cost. It answers two questions: what to move
so that a bigger model or a longer context fits, and what sits in a tier too slow
for how often it is read.

## 1. List every object

One row per object. Size it from a source, never from the parameter count alone:

| object | size from |
|---|---|
| weights on disk and in the page cache, by tensor group | `scripts/placement_map.py <checkpoint>` |
| weights, experts, draft model and KV cache on each rank | `scripts/rank_placement.py <server>`, see below |
| KV cache in tokens | "GPU KV cache size" in the log |
| KV in an external tier | its configured size; `vllm:kv_offload_*` metrics for use and traffic |
| lookup tables (n-gram, per-layer embeddings) | their tensor group; `EngramConfig` in the log says whether they sit on the GPU, in RAM or on disk |
| multimodal and draft model weights | their tensor groups; loaded even when no request uses them |
| peak activation, CUDA graphs, non-torch memory | the "Actual usage is" line in the log, per rank |
| pinned staging buffers, worker processes | host memory no other row explains |

`rank_placement.py` asks a running server for the tensors on every GPU, after packing
and splitting. Its docstring has the two server flags it needs. Read its tables in
order: **GPU memory** (what is free, per rank), **Layers** (which rank holds what),
**Experts** (slices of all, or whole ones divided), **Tensor groups** (format, shape
and kernel of the biggest). Grep `tensors.tsv` for single tensors.

For each object write: GiB, tier (GPU and rank, pinned RAM, shared memory, page
cache, disk), copies (tensor parallelism replicates some tensors; a file can also
sit in the page cache after it was loaded to the GPU), and whether its size grows
with context, concurrency, or neither.

Take the snapshot at 3 moments: after startup, under full load, and after hours of
real traffic. The page cache changes between them without any log line.

Done when the rows of each tier add up to what `nvidia-smi` and `/proc/meminfo`
report as used, with the remainder listed as **unexplained**.

## 2. Add heat

**Heat** is bytes read per engine step, or per request for data read once. Take it
from the copies section of `rank_timeline.py`, the KV connector's byte counters, and
the disk reads of the host (`iostat`); for data on the GPU estimate it from the
model's structure. A mixture of experts reads only the routed experts.

Measure the bandwidth of each link on this host, per GPU and with all GPUs copying
at once. Then, for each object outside GPU memory:

    time per step = heat / bandwidth + reads per step x latency / parallel reads

Small random disk reads are bound by the second term.

Done when every object above 1% of its tier has a size, a tier and a heat, each
labeled measured or estimated.

## 3. Read it

- **Cold data in a fast tier** is the room for a bigger model: weights nobody uses,
  files still cached after they were loaded to the GPU, KV stored but never read back.
- **Hot data in a slow tier** is a speed problem. In the timeline it shows as an
  idle GPU just before a host-to-GPU copy, with kernels at their normal speed.
- The page cache is **borrowed** memory: loading weights or growing pinned memory
  evicts it silently. Compare the cached GiB of a hot file with its size before every
  benchmark, and record it with the result.
- A rank that has memory left while another is full: shift layers between pipeline
  stages. The stage with the fewest KV blocks sets the KV size for all of them.
- "Model loading took" well above the rank's share of the checkpoint: look for
  replicated tensors, unpacked formats, or allocator fragmentation.

## 4. Budget a change

For a bigger model, a longer context or a move, fill one line per rank:

    weights + peak activation + graphs + non-torch + KV <= GPU memory x utilization

KV bytes per token = KV memory / KV tokens, read from the log of the same model.
It is not a constant of the hardware: linear attention, sliding windows and shared
layers change it. Then budget host RAM the same way: external KV tier + tables +
pinned buffers + processes + the peak while loading.

Over budget: move the object with the least heat per GiB first. State what each
move frees, its added time per step, and whether a copy that overlaps compute can
hide it. Check that vLLM supports the placement before you count on it; otherwise
list it as work to build.

Done when every rank and the host fit on paper with the margin stated, and each
proposed move has GiB freed and time per step, ready for the ceiling test in
section 6 of `SKILL.md`.

## Report

1. One table per tier: object, GiB, share, heat, label, and the unexplained rest.
2. A data flow diagram (Mermaid `flowchart`): tiers as boxes, objects inside, arrows
   with bytes per step and bandwidth.
3. Moves ranked by value: GiB freed or time saved, against cost and work to build.
