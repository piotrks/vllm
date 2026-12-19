# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check and time two-card sums for one pair of GPUs.

Every result is compared bit for bit with a float32 sum rounded once. JSON rows go to
`--out` as soon as they exist. Exit 0: all good, 1: crash or wrong card, 2: mismatch.
"""

import argparse
import os
import socket
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from layer import CARDS, emit, log

ROUTED, DENSE = 1536, 6144
DEFAULT_SIZES = sorted(
    {DENSE, *(m * size for m in (3, 6) for size in (ROUTED, DENSE, ROUTED + DENSE))}
)
FULL_SIZES = sorted(
    {m * s for m in (1, 2, 3, 4, 6, 512) for s in (ROUTED, DENSE, ROUTED + DENSE)}
)
SUMS_PER_GRAPH, BLOCKS = 10, 10


def time_sums(
    reduce: Callable[[torch.Tensor], torch.Tensor],
    size: int,
    rank: int,
    device: torch.device,
) -> tuple[bool, float]:
    """Return whether all outputs are exact, and the median us per sum."""
    inputs = [
        torch.randn(size // 2, generator=torch.Generator().manual_seed(r)).bfloat16()
        for r in range(2)
    ]
    want = (inputs[0].float() + inputs[1].float()).bfloat16().to(device)
    x = inputs[rank].to(device)
    for _ in range(3):
        reduce(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = [reduce(x) for _ in range(SUMS_PER_GRAPH)]
    replays = 100 if size <= 2**16 else 10
    samples = []
    for _ in range(BLOCKS + 2):
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        for _ in range(replays):
            graph.replay()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        samples.append(elapsed * 1e6 / replays / SUMS_PER_GRAPH)
    exact = all(torch.equal(out, want) for out in outputs)
    return exact, statistics.median(samples[2:])


def worker(rank: int, args: argparse.Namespace, port: int, failed: object) -> None:
    from vllm.distributed.device_communicators.pinned_host_all_reduce import (
        PinnedHostAllReduce,
    )
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    card, expected = torch.cuda.get_device_name(), CARDS[args.gpus[rank]]
    if not card.endswith(expected):
        raise RuntimeError(f"GPU {args.gpus[rank]} is {card}, expected {expected}")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank
    )
    group = dist.group.WORLD
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        pinned = PinnedHostAllReduce(group, device)
        if pinned.disabled:
            raise RuntimeError("PinnedHostAllReduce is disabled, see the warning above")
        nccl = PyNcclCommunicator(group, device)
        methods = {"pinned": pinned.all_reduce, "nccl": nccl.all_reduce}
        for size in args.sizes:
            for method, reduce in methods.items():
                if method == "pinned" and size > pinned.MAX_SIZE:
                    continue
                results: list = [None, None]
                dist.all_gather_object(results, time_sums(reduce, size, rank, device))
                ok = all(exact for exact, _ in results)
                if not ok:
                    failed.value = 1
                if rank == 0:
                    emit(
                        args.out,
                        kind="sum",
                        gpus=args.gpus,
                        cards=[CARDS[gpu] for gpu in args.gpus],
                        method=method,
                        bytes=size,
                        ok=ok,
                        us=round(max(us for _, us in results), 2),
                    )
        pinned.close()
        nccl.destroy()
    dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="JSON lines file to append to")
    parser.add_argument(
        "--gpus", type=int, nargs=2, choices=range(4), required=True, metavar="GPU"
    )
    parser.add_argument("--full", action="store_true", help="all sizes of the spec")
    args = parser.parse_args()
    args.sizes = FULL_SIZES if args.full else DEFAULT_SIZES
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpus))
    os.environ["NCCL_CUMEM_ENABLE"] = "0"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    failed = mp.get_context("spawn").Value("i", 0)
    log(f"start sums on GPUs {args.gpus}: {args.sizes} bytes")
    mp.spawn(worker, args=(args, port, failed), nprocs=2)
    return 2 if failed.value else 0


if __name__ == "__main__":
    sys.exit(main())
