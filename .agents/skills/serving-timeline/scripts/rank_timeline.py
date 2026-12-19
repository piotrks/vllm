# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show what every GPU rank does, on one clock, from vLLM torch profiler traces.

For each rank, prints:
- per step: wall time split into busy, blocked (only communication kernels that
  wait for a peer are running) and idle (nothing is running)
- per step: time and launch count of the top kernels, for each batch mix
- per step interval (start to start of consecutive execute_ events) by batch mix
  (decode, prefill, mixed, other): count, median, p95, max, and the 3 slowest steps
- the top CPU calls into CUDA on the thread that runs the steps
- host/device copies, 1 row per kind: MB and calls per step, GB/s while copying
- the timeline of a few steps from the middle of the trace. Each kernel belongs to
  the step that launched it, so step N is the same batch on every rank.

Usage, with the Python environment of vLLM:
    python rank_timeline.py ./vllm_profile --show 4
"""

import argparse
import gzip
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median
from typing import NamedTuple

import regex as re

GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
STEP = re.compile(r"execute_context_(\d+)\(.*\)_generation_(\d+)\(")
WAIT = re.compile(r"^ncclDevKernel_(Broadcast|SendRecv)")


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
    gpu, forwards, launches, calls, copies = [], [], {}, [], []
    for event in trace["traceEvents"]:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event["name"]
        start = base_us + float(event["ts"])
        end = start + float(event["dur"])
        args = event.get("args", {})
        correlation = args.get("correlation")
        if category in GPU_CATEGORIES:
            gpu.append((start, end, name, correlation))
            if category == "gpu_memcpy" and args.get("bytes"):
                copies.append((name, end - start, args["bytes"]))
        elif category in ("cuda_runtime", "cuda_driver"):
            launches[correlation] = start
            calls.append((event.get("tid"), name, end - start))
        elif category == "user_annotation" and name.startswith("execute_"):
            forwards.append((start, end, name, event.get("tid"), event.get("pid")))
    forwards.sort()
    starts = [f[0] for f in forwards]
    mixes = []
    for _, _, name, *_ in forwards:
        found = STEP.match(name)
        n, m = map(int, found.groups()) if found else (0, 0)
        mix = "decode" if not n else "prefill" if not m else "mixed"
        mixes.append(mix if n or m else "other")
    gaps = zip(starts, starts[1:])
    intervals = [(i, b - a, mixes[i]) for i, (a, b) in enumerate(gaps)]
    main_tid = Counter(f[3] for f in forwards).most_common(1)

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
        "pid": forwards[0][4] if forwards else None,
        "gpu": sorted(Event(s, e, name, part(c)) for s, e, name, c in gpu),
        "steps": len(forwards),
        "mixes": mixes,
        "intervals": intervals,
        "calls": [c[1:] for c in calls if main_tid and c[0] == main_tid[0][0]],
        "copies": copies,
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
    ]
    by_mix: dict[str, list[Event]] = defaultdict(list)
    for event in work:
        if event.part.startswith("step "):
            by_mix[rank["mixes"][int(event.part.split()[1])]].append(event)
    for mix, events in by_mix.items():
        out += kernel_rows(mix, events, rank["mixes"].count(mix), args.top)
    out += step_times(rank["intervals"]) + cuda_calls(rank["calls"], steps)
    return "\n".join(out + copy_rows(rank["copies"], steps))


def kernel_rows(mix: str, events: list[Event], steps: int, top: int) -> list[str]:
    kernels: dict[str, list[float]] = defaultdict(list)
    for event in events:
        kernels[short(event.name)].append(event.end - event.start)
    out = [f"{'ms':>8} {'calls':>7} {'us/call':>8}  kernel, {steps} {mix} steps"]
    for name, times in sorted(kernels.items(), key=lambda k: -sum(k[1]))[:top]:
        out.append(
            f"{sum(times) / steps / 1e3:8.2f} {len(times) / steps:7.1f}"
            f" {sum(times) / len(times):8.1f}  {name}"
        )
    return out


def step_times(intervals: list[tuple]) -> list[str]:
    by_mix: dict[str, list[float]] = defaultdict(list)
    for _, interval, mix in intervals:
        by_mix[mix].append(interval / 1e3)
    head = f"{'step ms':>8} {'count':>7} {'median':>8} {'p95':>8} {'max':>8}  mix"
    out = [head] if intervals else []
    for mix, ms in by_mix.items():
        ms.sort()
        p95 = ms[ceil(0.95 * len(ms)) - 1]
        out.append(
            f"{'':>8} {len(ms):7} {median(ms):8.2f} {p95:8.2f} {ms[-1]:8.2f}  {mix}"
        )
    slowest = sorted(intervals, key=lambda i: -i[1])[:3]
    if slowest:
        out.append(
            "slowest: "
            + ", ".join(f"step {i} {t / 1e3:.2f} ms {m}" for i, t, m in slowest)
        )
    return out


def cuda_calls(calls: list[tuple], steps: int) -> list[str]:
    by_name: dict[str, list[float]] = defaultdict(list)
    for name, dur in calls:
        by_name[name].append(dur)
    head = f"{'ms':>8} {'calls':>7} {'us/call':>8}  CPU call into CUDA"
    out = [head] if calls else []
    for name, durs in sorted(by_name.items(), key=lambda k: -sum(k[1]))[:5]:
        out.append(
            f"{sum(durs) / steps / 1e3:8.2f} {len(durs) / steps:7.1f}"
            f" {sum(durs) / len(durs):8.1f}  {name}"
        )
    return out


def copy_rows(copies: list[tuple], steps: int) -> list[str]:
    by_kind: dict[str, list[tuple]] = defaultdict(list)
    for name, dur, size in copies:
        by_kind[name.removeprefix("Memcpy ")].append((dur, size))
    out = [f"{'MB':>8} {'calls':>7} {'GB/s':>8}  copy"] if copies else []
    for kind, rows in sorted(by_kind.items(), key=lambda k: -sum(r[1] for r in k[1])):
        dur, size = sum(r[0] for r in rows), sum(r[1] for r in rows)
        rate = size / dur / 1e3 if dur else 0
        out.append(
            f"{size / steps / 1e6:8.2f} {len(rows) / steps:7.1f} {rate:8.2f}  {kind}"
        )
    return out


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
        default=WAIT,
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
    if not any(rows.values()):
        parser.error("no GPU work in the shown steps longer than --gap-us")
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
