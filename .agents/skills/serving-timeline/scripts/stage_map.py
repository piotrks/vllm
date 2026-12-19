# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map every moving part of one captured phase, as tables an agent can read and grep.

Reads vLLM torch profiler traces and optional CPU spans, puts them on one clock and
prints Markdown tables, from the answer down to the details:
- ranks: work + wait + idle per batch, which add up to the time per batch
- who works while who waits: each combination of rank states and its time per batch
- timeline: the states of all ranks, row by row, over a few batches
- kernels and CPU functions: time, launches and calls per batch

Writes to --out, every table with a header row:
- map.md: the printed tables
- kernels.tsv: every kernel with its full name, per batch mix, part and rank
- launches.tsv: every kernel launch of the timeline, in order, with the gap before it
- cpu.tsv, cpu_calls.tsv: every CPU function, and its calls during the timeline

CPU spans are optional: a folder with one <process id>.jsonl per process, one row per
call: [function, thread id, start ns since the epoch, duration ns]. That is the
clock of the torch traces. Wall time includes the time a function waits.

Usage, with the Python environment of vLLM:
    python stage_map.py ./vllm_profile --out ./map --cpu ./spans --label 0="GPU0 3090"
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median
from typing import NamedTuple

import regex as re
from rank_timeline import WAIT, Event, load, short

IDLE = "idle"
PARTS = {"forward": "model", "after forward": "sample"}
LEGEND = """\
- r<N>: GPU rank N. s<N>: engine step N, the same batch on every rank.
- model: forward pass. sample: sampling and drafts. wait: only kernels that spin until
  a peer arrives. idle: nothing runs on the GPU.
- batch: a step with tokens. "per batch" divides by the number of these steps.
- k<N>: kernel id, the same in every table and file. An all-reduce counts as work,
  although it includes waiting for the slowest rank."""


class Span(NamedTuple):
    start: float
    end: float
    process: str
    name: str


class Segment(NamedTuple):
    start: float
    end: float
    states: tuple[str, ...]


def kernel(name: str) -> str:
    """Kernel name without return type and arguments. Template values stay, since
    they show the shape."""
    name = name.replace("(anonymous namespace)::", "")
    if name.startswith(("Memcpy", "Memset")):
        return name
    depth, begin = 0, 0
    for i, char in enumerate(name):
        if char == "<":
            depth += 1
        elif char == ">":
            depth = max(0, depth - 1)
        elif not depth and char == " ":
            begin = i + 1
        elif not depth and char == "(":
            return name[begin:i]
    return name[begin:]


def table(header: list[str], rows: Iterable[Iterable]) -> list[str]:
    """Markdown table: at most 3 decimals."""

    def cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.3f}".rstrip("0").rstrip(".")
        return str(value).replace("|", "/")

    body = ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *body, ""]


def write_tsv(path: Path, header: list[str], rows: Iterable[Iterable]) -> None:
    with open(path, "w") as f:
        for row in (header, *rows):
            cells = (f"{v:.3f}" if isinstance(v, float) else str(v) for v in row)
            f.write("\t".join(cells) + "\n")


def rank_number(path: Path) -> int:
    return int(re.search(r"rank(\d+)", path.name)[1])


def step_of(event: Event) -> int | None:
    return int(event.part.split()[1]) if event.part.startswith("step ") else None


def runs(events: list[Event], wait: re.Pattern, gap_us: float) -> list[list]:
    """Rows [start, end, state, is wait] of one rank: kernels of one state closer than
    gap_us count as one run, and shorter runs are dropped."""
    latest: dict[str, list] = {}
    out = []
    for event in events:
        blocked = bool(wait.search(event.name))
        if blocked:
            state = f"wait {short(event.name).removeprefix('ncclDevKernel_')}"
        else:
            _, step, part = event.part.split(" ", 2)
            state = f"s{step} {PARTS[part]}"
        run = latest.get(state)
        if run and event.start - run[1] < gap_us:
            run[1] = max(run[1], event.end)
        else:
            latest[state] = run = [event.start, event.end, state, blocked]
            out.append(run)
    return [run for run in out if run[1] - run[0] >= gap_us]


def segments(
    ranks: list[list[list]], start: float, end: float, gap_us: float
) -> list[Segment]:
    """Cut start..end wherever a rank changes its state. Work hides a wait."""
    edges = defaultdict(list)
    for i, rank in enumerate(ranks):
        for begin, stop, state, blocked in rank:
            if stop > start and begin < end:
                edges[max(begin, start)].append((i, 1, (blocked, state)))
                edges[min(stop, end)].append((i, -1, (blocked, state)))
    active: list[Counter] = [Counter() for _ in ranks]
    out: list[Segment] = []
    times = sorted({start, end, *edges})
    for begin, stop in zip(times, times[1:]):
        for i, change, state in edges[begin]:
            active[i][state] += change
        states = tuple(
            min((s for s, n in rank.items() if n > 0), default=(True, IDLE))[1]
            for rank in active
        )
        if out and (out[-1].states == states or stop - begin < gap_us):
            out[-1] = out[-1]._replace(end=stop)
        else:
            out.append(Segment(begin, stop, states))
    return out


def load_spans(folder: Path, names: dict[str, str]) -> list[Span]:
    spans = []
    for path in sorted(folder.glob("*.jsonl")):
        process = names.get(path.stem, path.stem)
        with open(path) as f:
            for line in f:
                name, _, begin, duration = json.loads(line)
                spans.append(Span(begin / 1e3, (begin + duration) / 1e3, process, name))
    return sorted(spans)


def clip(spans: list[Span], start: float, end: float) -> list[Span]:
    """Spans inside start..end. Longer ones wait for work that is not in the trace."""
    return [span for span in spans if start <= span.start and span.end <= end]


def spread(us: list[float]) -> tuple[float, float, float]:
    us = sorted(us)
    return median(us) / 1e3, us[ceil(0.95 * len(us)) - 1] / 1e3, us[-1] / 1e3


def batch_rows(rank: dict) -> list[tuple]:
    """Time from one batch to the next on one rank, steps without tokens included."""
    batches: list[list] = []
    for step, interval, mix in rank["intervals"]:
        if mix != "other" or not batches:
            batches.append([step, 0.0, mix])
        batches[-1][1] += interval
    rows = []
    for mix in dict.fromkeys(b[2] for b in batches):
        chosen = [b for b in batches if b[2] == mix]
        slowest = sorted(chosen, key=lambda b: -b[1])[:3]
        slow = ", ".join(f"s{step} {us / 1e3:.2f}" for step, us, _ in slowest)
        rows.append((mix, len(chosen), *spread([b[1] for b in chosen]), slow))
    return rows


def kernel_tables(
    ranks: dict[int, dict], out: Path, top: int
) -> tuple[list[str], dict[str, str]]:
    """Kernel tables per batch mix and part, and the id of every kernel."""
    times: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    totals: Counter = Counter()
    for number, rank in ranks.items():
        for event in rank["gpu"]:
            if (step := step_of(event)) is None:
                continue
            name, us = kernel(event.name), event.end - event.start
            mix, part = rank["mixes"][step], PARTS[event.part.split(" ", 2)[2]]
            times[mix, part][name, number].append(us)
            totals[name] += us
    ids = {name: f"k{i}" for i, (name, _) in enumerate(totals.most_common(), 1)}
    mixes = next(iter(ranks.values()))["mixes"]
    lines, rows = [], []
    for (mix, part), by_kernel in sorted(times.items()):
        steps = mixes.count(mix)
        ms = {key: sum(us) / steps / 1e3 for key, us in by_kernel.items()}
        for (name, number), us in sorted(by_kernel.items(), key=lambda k: -sum(k[1])):
            launches = len(us) / steps
            row = (mix, part, f"r{number}", ids[name], ms[name, number], launches)
            rows.append((*row, median(us), max(us), name))
        names = sorted(
            {k[0] for k in ms}, key=lambda n: -sum(ms.get((n, r), 0) for r in ranks)
        )
        if mix == "other":
            continue
        shown, rest = names[:top], names[top:]
        lines += [f"### {mix} batch, {part}", ""]
        body = [
            (
                ids[name],
                *(ms.get((name, r), 0.0) for r in ranks),
                *(len(by_kernel.get((name, r), ())) / steps for r in ranks),
                max(max(by_kernel.get((name, r), (0.0,))) for r in ranks),
                name if len(name) <= 90 else name[:90] + "...",
            )
            for name in shown
        ]
        for label, group in ((f"{len(rest)} more", rest), ("sum", names)):
            if not group:
                continue
            body.append(
                (
                    label,
                    *(sum(ms.get((n, r), 0.0) for n in group) for r in ranks),
                    *(
                        sum(len(by_kernel.get((n, r), ())) for n in group) / steps
                        for r in ranks
                    ),
                    "",
                    "in kernels.tsv" if group is rest else "",
                )
            )
        header = [
            "id",
            *(f"r{r} ms" for r in ranks),
            *(f"r{r} launches" for r in ranks),
        ]
        lines += table([*header, "longest us", "kernel"], body)
    header = "mix part rank id ms_per_batch launches_per_batch median_us max_us kernel"
    write_tsv(out / "kernels.tsv", header.split(), rows)
    return lines, ids


def cpu_table(spans: list[Span], batches: int, out: Path, least: float) -> list[str]:
    calls: dict[tuple, list[float]] = defaultdict(list)
    for span in spans:
        calls[span.process, span.name].append(span.end - span.start)
    rows = [
        (process, name, sum(us) / batches / 1e3, len(us) / batches, *spread(us))
        for (process, name), us in calls.items()
    ]
    rows.sort(key=lambda row: (row[0], -row[2]))
    header = "process function ms_per_batch calls_per_batch median_ms p95_ms max_ms"
    write_tsv(out / "cpu.tsv", header.split(), rows)
    shown = [row for row in rows if row[2] >= least]
    note = (
        "Wall time, waits included. Functions nest, so rows do not add up."
        f" {len(rows) - len(shown)} functions under {least:g} ms per batch are only in"
        " cpu.tsv."
    )
    return [
        "## CPU functions",
        "",
        note,
        "",
        *table([name.replace("_", " ") for name in header.split()], shown),
    ]


def label(text: str) -> tuple[int, str]:
    rank, name = text.split("=", 1)
    return int(rank), name


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("trace_dir", type=Path, help="one phase, one trace per rank")
    parser.add_argument("--out", type=Path, required=True, help="folder for the files")
    parser.add_argument("--cpu", type=Path, help="folder with CPU spans")
    parser.add_argument(
        "--label", type=label, action="append", default=[], help="RANK=NAME, repeatable"
    )
    parser.add_argument("--show", type=int, default=3, help="batches in the timeline")
    parser.add_argument("--top", type=int, default=20, help="kernels per table")
    parser.add_argument("--gap-us", type=float, default=100, help="shortest state")
    parser.add_argument(
        "--cpu-ms", type=float, default=0.05, help="least CPU time per batch printed"
    )
    parser.add_argument(
        "--wait",
        type=re.compile,
        default=WAIT,
        help="regex of kernels that spin until a peer arrives",
    )
    parser.add_argument("--workers", type=int, default=4, help="traces read at once")
    args = parser.parse_args()

    paths = sorted(args.trace_dir.glob("*rank*.pt.trace.json*"), key=rank_number)
    numbers = [rank_number(path) for path in paths]
    if not paths:
        parser.error(f"no worker traces (*rank*.pt.trace.json*) in {args.trace_dir}")
    if len(set(numbers)) < len(numbers):
        parser.error(f"more than one trace per rank in {args.trace_dir}")
    with ProcessPoolExecutor(args.workers) as pool:
        loaded = zip(numbers, pool.map(load, paths))
        ranks = {number: rank for number, rank in loaded if rank["gpu"]}
    counts = {rank["steps"] for rank in ranks.values()}
    if len(counts) != 1 or 0 in counts:
        parser.error(f"cannot match steps across ranks, steps per rank: {counts}")
    mixes = next(iter(ranks.values()))["mixes"]
    batches = [step for step, mix in enumerate(mixes) if mix != "other"]
    if not batches:
        parser.error("no step with tokens in the traces")

    # Waits before the first and after the last kernel belong to no batch.
    stepped = {
        n: [e for e in r["gpu"] if step_of(e) is not None] for n, r in ranks.items()
    }
    work = [e for es in stepped.values() for e in es if not args.wait.search(e.name)]
    if not work:
        parser.error("no GPU work in the steps")
    start, end = min(e.start for e in work), max(e.end for e in work)
    states = [runs(events, args.wait, args.gap_us) for events in stepped.values()]
    cut = segments(states, start, end, args.gap_us)
    per_batch = len(batches) * 1e3

    args.out.mkdir(parents=True, exist_ok=True)
    names = dict(args.label)
    heads = [f"r{n} {names.get(n, '')}".strip() for n in ranks]
    counted = ", ".join(f"{n} {mix}" for mix, n in Counter(mixes).items())
    measured = (
        f"Measured: {(end - start) / 1e3:.1f} ms, steps: {counted}."
        f" Time per batch: {(end - start) / per_batch:.3f} ms. Files: {args.out}"
    )
    lines = [
        f"# Map of {args.trace_dir.name}",
        "",
        measured,
        "",
        LEGEND,
        "",
        "## Ranks, ms per batch",
        "",
        "work + wait + idle = time per batch. The most work sets the pace.",
        "",
    ]
    rows = []
    for i, head in enumerate(heads):
        spent: Counter = Counter()
        for segment in cut:
            kind = segment.states[i].split()
            spent[kind[-1] if kind[0] != "wait" else "wait"] += (
                segment.end - segment.start
            ) / per_batch
        parts = [float(spent[k]) for k in ("model", "sample", "wait", IDLE)]
        rows.append((head, parts[0] + parts[1], *parts, sum(parts)))
    lines += table(["rank", "work", "model", "sample", "wait", "idle", "sum"], rows)

    together: dict[tuple, list[float]] = defaultdict(list)
    for segment in cut:
        kinds = tuple(re.sub(r"^s\d+ ", "", state) for state in segment.states)
        together[kinds].append(segment.end - segment.start)
    ranked = sorted(together.items(), key=lambda t: -sum(t[1]))
    lines += ["## Who works while who waits", ""]
    lines += table(
        ["ms per batch", "% of time", "times per batch", "longest ms", *heads],
        (
            (
                sum(us) / per_batch,
                f"{100 * sum(us) / (end - start):.1f}",
                len(us) / len(batches),
                max(us) / 1e3,
                *kinds,
            )
            for kinds, us in ranked
        ),
    )
    lines += [f"## Batch start to next batch start on {heads[0]}, ms", ""]
    lines += table(
        ["mix", "batches", "median", "p95", "max", "slowest"],
        batch_rows(next(iter(ranks.values()))),
    )

    middle = len(batches) // 2
    shown = batches[middle : middle + args.show]
    after = batches[middle + args.show] if middle + args.show < len(batches) else None
    first = min(e.start for e in work if step_of(e) == shown[0])
    last = min((e.start for e in work if step_of(e) == after), default=end)
    processes = {str(rank["pid"]): f"r{n}" for n, rank in ranks.items()}
    spans = load_spans(args.cpu, processes) if args.cpu else []
    if args.cpu and not clip(spans, start, end):
        parser.error(f"no CPU spans inside the traced time in {args.cpu}")

    lines += [f"## Timeline, batches {', '.join(f's{s}' for s in shown)}", ""]
    if spans:
        lines += ["cpu: if a rank idles, the functions that run most of that time.", ""]
    rows = []
    for segment in cut:
        begin, stop = max(segment.start, first), min(segment.end, last)
        if begin >= stop:
            continue
        busy = set()
        if IDLE in segment.states:
            busy = {
                f"{s.process} {s.name}"
                for s in spans
                if min(s.end, stop) - max(s.start, begin) > (stop - begin) / 2
            }
        row = ((begin - first) / 1e3, (stop - first) / 1e3, (stop - begin) / 1e3)
        rows.append(
            (*row, *segment.states, *([", ".join(sorted(busy))] if spans else []))
        )
    cpu = ["cpu"] if spans else []
    lines += table(["start ms", "end ms", "ms", *heads, *cpu], rows)

    tables, ids = kernel_tables(ranks, args.out, args.top)
    lines += ["## Kernels, per batch, waits included", "", *tables]
    if spans:
        inside = clip(spans, start, end)
        lines += cpu_table(inside, len(batches), args.out, args.cpu_ms)
        write_tsv(
            args.out / "cpu_calls.tsv",
            ["start_ms", "ms", "process", "function"],
            (
                ((s.start - first) / 1e3, (s.end - s.start) / 1e3, s.process, s.name)
                for s in clip(spans, first, last)
            ),
        )
    launches = []
    for number, events in stepped.items():
        reached = first
        for e in events:
            if first <= e.start < last:
                _, step, part = e.part.split(" ", 2)
                name = kernel(e.name)
                launches.append(
                    (
                        f"r{number}",
                        f"s{step}",
                        PARTS[part],
                        (e.start - first) / 1e3,
                        e.end - e.start,
                        e.start - reached,
                        ids[name],
                        name[:60],
                    )
                )
                reached = max(reached, e.end)
    header = "rank step part start_ms us gap_before_us id kernel"
    write_tsv(args.out / "launches.tsv", header.split(), launches)
    text = "\n".join(lines)
    (args.out / "map.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
