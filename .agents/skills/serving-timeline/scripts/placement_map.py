# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show where the data of a vLLM deployment lives: disk, host RAM and GPUs.

Prints:
- per tensor group of a safetensors checkpoint: tensors, GiB on disk, and GiB of it
  in the page cache now
- host memory by use, and memory in use per GPU

Reads only file headers and kernel counters, so it is safe next to a live server.
Linux only. Run it as the owner of the files: for others the kernel reports every
page as cached.

Usage, with the Python environment of vLLM:
    python placement_map.py /path/to/checkpoint --top 20
"""

import argparse
import ctypes
import json
import mmap
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import regex as re

GIB = 2**30
HOST_FIELDS = ("MemTotal", "MemAvailable", "Cached", "Shmem", "AnonPages", "Mlocked")


def cached_pages(path: Path) -> np.ndarray:
    """Return the running count of cached pages, with a leading 0."""
    libc = ctypes.CDLL(None, use_errno=True)
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
    ):
        view = np.frombuffer(mapped, dtype=np.uint8)
        pages = np.zeros(-(-len(view) // mmap.PAGESIZE), dtype=np.uint8)
        failed = libc.mincore(
            ctypes.c_void_p(view.ctypes.data),
            ctypes.c_size_t(len(view)),
            ctypes.c_void_p(pages.ctypes.data),
        )
        del view
    if failed:
        raise OSError(ctypes.get_errno(), f"mincore failed for {path}")
    return np.concatenate(([0], np.cumsum(pages & 1, dtype=np.int64)))


def checkpoint_groups(directory: Path) -> dict[str, list[float]]:
    """Map each tensor name, with layer and expert numbers removed, to
    [tensors, bytes, cached bytes]."""
    groups: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0])
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_size))
        cached = cached_pages(path)
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = (8 + header_size + x for x in tensor["data_offsets"])
            if start == end:
                continue
            first, last = start // mmap.PAGESIZE, -(-end // mmap.PAGESIZE)
            share = (cached[last] - cached[first]) / (last - first)
            group = groups[re.sub(r"\.\d+(?=\.|$)", ".N", name)]
            group[0] += 1
            group[1] += end - start
            group[2] += share * (end - start)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--top", type=int, default=20, help="tensor groups to show")
    args = parser.parse_args()

    groups = checkpoint_groups(args.checkpoint)
    if not groups:
        parser.error(f"no safetensors files in {args.checkpoint}")
    rows = sorted(groups.items(), key=lambda item: -item[1][1])
    rest = [sum(column) for column in zip(*(row for _, row in rows[args.top :]))]
    total = [sum(column) for column in zip(*groups.values())]
    print("checkpoint\n   tensors  disk GiB  in RAM GiB  group")
    for name, (count, size, cached) in [
        *rows[: args.top],
        *([(f"{len(rows) - args.top} smaller groups", rest)] if rest else []),
        ("total", total),
    ]:
        print(f"{count:10d} {size / GIB:9.2f} {cached / GIB:11.2f}  {name}")

    meminfo = dict(
        line.split(":") for line in Path("/proc/meminfo").read_text().splitlines()
    )
    print("\nhost GiB (Cached includes Shmem)")
    for field in HOST_FIELDS:
        print(f"{int(meminfo[field].split()[0]) / 2**20:10.1f}  {field}")

    if shutil.which("nvidia-smi"):
        query = "--query-gpu=index,name,memory.used,memory.total"
        print("\nGPUs", flush=True)
        subprocess.run(["nvidia-smi", query, "--format=csv"], check=True)


if __name__ == "__main__":
    main()
