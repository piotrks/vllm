# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show what every GPU rank does, on one clock, from vLLM torch profiler traces.

For each rank, prints:
- per step: wall time split into busy, blocked (only communication kernels that
  wait for a peer are running) and idle (nothing is running)
- per step: time and launch count of the top kernels
- the timeline of a few steps from the middle of the trace. Each kernel belongs to
  the step that launched it, so step N is the same batch on every rank.

Usage, with the Python environment of vLLM:
    python rank_timeline.py ./vllm_profile --show 4
"""

import argparse
import gzip
import json
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import regex as re

GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")


class Event(NamedTuple):
    start: float
    end: float
    name: str
    part: str


def load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    base_us = trace.get("baseTimeNanoseconds", 0) / 1e3
    gpu, forwards, launches = [], [], {}
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event["name"]
        start = base_us + float(event["ts"])
        end = start + float(event["dur"])
        correlation = event.get("args", {}).get("correlation")
        if category in GPU_CATEGORIES:
            gpu.append((start, end, name, correlation))
        elif category in ("cuda_runtime", "cuda_driver"):
            launches[correlation] = start
        elif category == "user_annotation" and name.startswith("execute_"):
            forwards.append((start, end))
    forwards.sort()
    starts = [start for start, _ in forwards]

    def part(correlation: int | None) -> str:
        launched = launches.get(correlation)
        step = bisect_right(starts, launched) - 1 if launched is not None else -1
        if step < 0:
            return "before first step"
        inside = launched <= forwards[step][1]
        return f"step {step} " + ("forward" if inside else "after forward")

    rank = re.search(r"(?:dp\d.*_)?rank\d+", path.name)
    return {
        "label": rank.group() if rank else path.name,
        "gpu": sorted(Event(s, e, name, part(c)) for s, e, name, c in gpu),
        "steps": len(forwards),
    }


def total(events: list[Event]) -> float:
    """Time covered by events sorted by start, counting overlaps once."""
    covered, reached = 0.0, float("-inf")
    for event in events:
        covered += max(0.0, event.end - max(event.start, reached))
        reached = max(reached, event.end)
    return covered


def short(name: str) -> str:
    name = name.replace("(anonymous namespace)::", "").removeprefix("void ")
    return re.split(r"[<(]", name)[0][:60]


def summarize(rank: dict, args: argparse.Namespace) -> str:
    gpu, steps = rank["gpu"], rank["steps"] or 1
    work = [e for e in gpu if not args.wait.search(e.name)]
    wall = max(e.end for e in gpu) - gpu[0].start
    busy, active = total(work), total(gpu)
    scale = steps * 1e3
    blocked, idle = active - busy, wall - active
    out = [
        f"\n== {rank['label']}: ms per step, {rank['steps']} steps",
        (
            f"wall {wall / scale:.2f} = busy {busy / scale:.2f} +"
            f" blocked {blocked / scale:.2f} + idle {idle / scale:.2f}"
        ),
        f"{'ms':>8} {'calls':>7} {'us/call':>8}  kernel",
    ]
    kernels: dict[str, list[float]] = defaultdict(list)
    for event in work:
        kernels[short(event.name)].append(event.end - event.start)
    for name, times in sorted(kernels.items(), key=lambda k: -sum(k[1]))[: args.top]:
        out.append(
            f"{sum(times) / scale:8.2f} {len(times) / steps:7.1f}"
            f" {sum(times) / len(times):8.1f}  {name}"
        )
    return "\n".join(out)


def timeline(rank: dict, args: argparse.Namespace, first: int) -> list[tuple]:
    """Rows (start, end, label, launches) that follow each other without overlap."""
    parts = {
        f"step {step} {where}"
        for step in range(first, first + args.show)
        for where in ("forward", "after forward")
    }
    spans: list[list] = []
    for event in rank["gpu"]:
        if event.part not in parts or args.wait.search(event.name):
            continue
        last = spans[-1] if spans else None
        if last and last[2] == event.part and event.start - last[1] <= args.gap_us:
            last[1] = max(last[1], event.end)
            last[3] += 1
        else:
            start = max(event.start, last[1]) if last else event.start
            spans.append([start, max(start, event.end), event.part, 1])

    waits = [e for e in rank["gpu"] if args.wait.search(e.name)]
    rows: list[tuple] = []
    for span in spans:
        if span[1] - span[0] < args.gap_us:
            continue
        if rows and span[0] - rows[-1][1] > args.gap_us:
            start, end = rows[-1][1], span[0]
            inside = [
                Event(max(e.start, start), min(e.end, end), e.name, e.part)
                for e in waits
                if e.start < end and e.end > start
            ]
            label = "idle"
            if total(inside) > (end - start) / 2:
                longest = max(inside, key=lambda e: e.end - e.start)
                label = f"blocked in {short(longest.name)}"
            rows.append((start, end, label, 0))
        rows.append(tuple(span))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--show", type=int, default=4, help="steps in the timeline")
    parser.add_argument("--top", type=int, default=12, help="kernels per rank")
    parser.add_argument("--gap-us", type=float, default=100, help="shortest row shown")
    parser.add_argument("--mermaid", action="store_true", help="also print a gantt")
    parser.add_argument(
        "--wait",
        type=re.compile,
        default=r"^ncclDevKernel_(Broadcast|SendRecv)",
        help="regex of kernels that spin until a peer arrives",
    )
    parser.add_argument("--workers", type=int, default=4, help="traces read at once")
    args = parser.parse_args()

    paths = sorted(args.trace_dir.glob("*rank*.pt.trace.json*"))
    if not paths:
        parser.error(f"no worker traces (*rank*.pt.trace.json*) in {args.trace_dir}")
    with ProcessPoolExecutor(args.workers) as pool:
        ranks = [rank for rank in pool.map(load, paths) if rank["gpu"]]
    if not ranks:
        parser.error("the traces contain no GPU events")
    for rank in ranks:
        print(summarize(rank, args))

    counts = {rank["steps"] for rank in ranks}
    if len(counts) > 1 or 0 in counts:
        parser.error(f"cannot match steps across ranks, steps per rank: {counts}")
    first = counts.pop() // 2
    rows = {rank["label"]: timeline(rank, args, first) for rank in ranks}
    origin = min(r[0][0] for r in rows.values() if r)
    gantt = ["gantt", "    title ms", "    dateFormat x", "    axisFormat %S.%L"]
    for label, rank_rows in rows.items():
        print(f"\n== {label}: timeline")
        print(f"{'start':>8} {'end':>8} {'ms':>8} {'launches':>8}")
        gantt.append(f"    section {label}")
        for start, end, what, launches in rank_rows:
            start, end = start - origin, end - origin
            print(
                f"{start / 1e3:8.2f} {end / 1e3:8.2f} {(end - start) / 1e3:8.2f}"
                f" {launches:8}  {what}"
            )
            style = "crit, " if what.startswith("blocked") else "done, "
            state = "" if launches else style
            gantt.append(f"    {what} :{state}{start:.0f}, {end:.0f}")
    if args.mermaid:
        print("\n" + "\n".join(gantt))


if __name__ == "__main__":
    main()
