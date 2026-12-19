# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check and time NemoChonk's expert and dense kernels on one card.

Spec: docs/specs/nemochonk-rig/spec.md. `--check` compares each kernel with a plain
decode of the released weights; without it each kernel is timed. JSON rows go to
`--out` as soon as they exist. Exit 0: all good, 1: an arm crashed (or a corrupted
scale was missed), 2: wrong numbers.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

CACHE = Path("~/.cache/vllm-nemochonk").expanduser()
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(CACHE / "site")]
os.environ.setdefault("HUMMING_CACHE_DIR", str(CACHE / "humming"))
import torch
import torch.nn.functional as F

import vllm

vllm.__path__.append("/home/piotrks/workspace/vllm/vllm")

CARDS = ("RTX 3090", "RTX 4090", "RTX 4090", "RTX 3090")
EXPERTS, TOPK, HIDDEN, LIMIT, BLOCK = 512, 10, 768, 16.0, 32
FP4_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
TOLERANCE = 0.01
ROTATE_BYTES = 256 * 2**20
DENSE = {
    "shared_w1": (4096, 3072, "n", "mxfp8"),
    "shared_w2": (3072, 4096, "k", "mxfp8"),
    "ffn_w1": (12288, 3072, "n", "mxfp8"),
    "ffn_w2": (3072, 12288, "k", "mxfp8"),
    "gdp_gate": (18432, 3072, "n", "bf16"),
    "gdp_out": (3072, 1536, "k", "bf16"),
    "head": (262144, 3072, "n", "bf16"),
}

Run = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class Experts(NamedTuple):
    w1: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s2: torch.Tensor
    expert_map: torch.Tensor | None


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def emit(path: Path | None, **row: object) -> None:
    line = json.dumps(row)
    log(line)
    if path:
        with path.open("a") as f:
            f.write(line + "\n")


def load_sample(device: torch.device) -> dict[str, torch.Tensor]:
    index = json.loads((CACHE / "real/sample.json").read_text())
    data = bytearray((CACHE / "real/sample.bin").read_bytes())
    dtypes = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16}
    return {
        name.removeprefix("layers.12."): torch.frombuffer(
            data[t["at"] : t["at"] + t["len"]], dtype=dtypes[t["dtype"]]
        )
        .view(t["shape"])
        .to(device)
        for name, t in index.items()
    }


def make_experts(sample: dict[str, torch.Tensor], arm: str) -> Experts:
    """Tile the 4 real experts; w1 rows roll by a different amount per expert."""
    local = EXPERTS // 2 if arm == "ep" else EXPERTS

    def tile(name: str, roll: int) -> torch.Tensor:
        real = [sample[f"experts.{i}.{name}"] for i in range(4)]
        return torch.stack([real[e % 4].roll(roll * e, 0) for e in range(local)])

    w1, s1 = tile("w1.weight", 7), tile("w1.weight_scale", 7)
    w2, s2 = tile("w2.weight", 0), tile("w2.weight_scale", 0)
    expert_map = None
    if arm == "half":
        n = w1.shape[1] // 2
        w1, s1 = w1[:, :n].contiguous(), s1[:, :n].contiguous()
        w2 = w2[..., : n // 2].contiguous()
        s2 = s2[..., : n // BLOCK].contiguous()
    if arm == "ep":
        expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device=w1.device)
        expert_map[:local] = torch.arange(local, dtype=torch.int32)
    return Experts(w1, w2, s1, s2, expert_map)


def make_inputs(
    rows: int, seed: int, device: torch.device, busy_half: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=gen).bfloat16()
    weights = torch.randn(rows, TOPK, generator=gen).softmax(-1)
    ids = torch.rand(rows, EXPERTS, generator=gen).topk(TOPK).indices
    if busy_half and (ids < EXPERTS // 2).sum() * 2 < ids.numel():
        ids = (ids + EXPERTS // 2) % EXPERTS
    return x.to(device), weights.to(device), ids.int().to(device)


def decode_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    values = torch.tensor(FP4_VALUES, device=weight.device)
    codes = torch.stack([weight & 15, weight >> 4], -1).flatten(1).long()
    blocks = torch.exp2(scale.float() - 127).repeat_interleave(BLOCK, 1)
    return torch.cat([values, -values])[codes] * blocks


def reference(experts: Experts, rounded: bool = True) -> Run:
    def bf16(t: torch.Tensor) -> torch.Tensor:
        return t.bfloat16().float() if rounded else t

    def run(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in ids.unique().tolist():
            local = expert
            if experts.expert_map is not None:
                local = int(experts.expert_map[expert])
                if local < 0:
                    continue
            row, slot = (ids == expert).nonzero(as_tuple=True)
            w1 = decode_fp4(experts.w1[local], experts.s1[local])
            w2 = decode_fp4(experts.w2[local], experts.s2[local])
            h = bf16(x[row].float() @ w1.T)
            h = bf16(bf16(LIMIT * torch.tanh(h / LIMIT)).relu().square())
            out.index_add_(0, row, bf16(h @ w2.T * weights[row, slot, None]))
        return out

    return run


def marlin(experts: Experts) -> Run:
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from vllm.scalar_type import scalar_types

    layer = SimpleNamespace(params_dtype=torch.bfloat16)
    w1, w2, s1, s2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        layer, *experts[:4], None, None
    )
    config = ApplyMoEActivationConfig(activation_clamped_relu2_limit=LIMIT)

    def run(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return fused_marlin_moe(
            x,
            w1,
            w2,
            None,
            None,
            s1,
            s2,
            weights,
            ids,
            quant_type_id=scalar_types.float4_e2m1f.id,
            global_num_experts=EXPERTS,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
            expert_map=experts.expert_map,
            activation_config=config,
        )

    return run


def humming(experts: Experts, grouped: bool = False) -> Run:
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe
    from vllm.model_executor.layers.quantization.utils.humming import (
        get_humming_moe_quant_config,
    )

    local, n = experts.w1.shape[:2]
    activation = MoEActivation.CLAMPED_RELU2_NO_MUL
    layer = torch.nn.Module()
    layer.layer_name = "experts"
    layer.params_dtype = torch.bfloat16
    layer.moe_config = FusedMoEConfig(
        num_experts=EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=n,
        num_local_experts=local,
        num_logical_experts=EXPERTS,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        in_dtype=torch.bfloat16,
        device=experts.w1.device,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
        activation_clamped_relu2_limit=LIMIT,
    )
    fused_humming_moe.HummingExpertsBase.prepare_mxfp4_weights(
        layer, *(t.clone() for t in experts[:4]), None, None, activation_key=None
    )
    cls = (
        fused_humming_moe.HummingGroupedExperts
        if grouped
        else fused_humming_moe.HummingIndexedExperts
    )
    kernel = cls(
        moe_config=layer.moe_config, quant_config=get_humming_moe_quant_config(layer)
    )

    def run(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        shapes = kernel.workspace_shapes(
            len(x), n, HIDDEN, TOPK, EXPERTS, local, None, activation
        )
        space13, space2 = (
            torch.empty(shape, dtype=x.dtype, device=x.device) for shape in shapes[:2]
        )
        out = torch.empty_like(x)
        with override_forward_context(SimpleNamespace(dp_metadata=None)):
            kernel.apply(
                output=out,
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=weights,
                topk_ids=ids,
                activation=activation,
                global_num_experts=EXPERTS,
                expert_map=experts.expert_map,
                a1q_scale=None,
                a2_scale=None,
                workspace13=space13,
                workspace2=space2,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )
        return out

    return run


KERNELS: dict[str, Callable[[Experts], Run]] = {
    "reference": lambda experts: reference(experts, rounded=False),
    "marlin": marlin,
    "humming": humming,
    "humming_grouped": lambda experts: humming(experts, grouped=True),
}


def quantize_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same maths as the loader, `quantize_weight_to_mxfp8` in mistral5's model.py."""
    mantissa, exponent = torch.frexp(scale)
    assert (mantissa == 0.5).all(), "dense scales must be powers of two"
    values = weight.float() / scale.repeat_interleave(BLOCK, 1)
    limit = torch.finfo(torch.float8_e4m3fn).max
    codes = values.clamp(-limit, limit).to(torch.float8_e4m3fn)
    return codes, (exponent + 126).to(torch.uint8)


def marlin_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return `run(x, packed_weight)` with the packed weight as `run.weight`."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_workspace,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear,
        prepare_mxfp8_layer_for_marlin,
    )

    n, k = weight.shape
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    torch.set_default_dtype(torch.bfloat16)
    prepare_mxfp8_layer_for_marlin(layer)
    torch.set_default_dtype(torch.float32)
    workspace = get_marlin_workspace(weight.device)

    def run(x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return apply_mxfp8_marlin_linear(x, packed, layer.weight_scale, workspace, n, k)

    run.weight = layer.weight.data
    return run


def time_graph(calls: list[Callable[[], torch.Tensor]]) -> dict[str, float]:
    """Time one call in us: a CUDA graph of all calls, replayed between events."""
    for call in calls:
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in 2 * calls:
            call()
    warm_until = time.monotonic() + 0.3
    while time.monotonic() < warm_until:
        graph.replay()
        torch.cuda.synchronize()
    samples = []
    for _ in range(20):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(3):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (6 * len(calls)))
    return {
        "us": round(statistics.median(samples), 2),
        "us_min": round(min(samples), 2),
        "us_max": round(max(samples), 2),
    }


class Bench:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device(args.device)
        self.card = "cpu"
        if args.device == "cuda":
            self.card = torch.cuda.get_device_name()
            if not self.card.endswith(CARDS[args.gpu]):
                raise SystemExit(f"wrong card on GPU {args.gpu}: {self.card}")
        self.sample = load_sample(self.device)
        self.crashed = self.wrong = self.checked = 0

    def emit(self, **row: object) -> None:
        if self.args.device == "cuda":
            row["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        out = None if self.args.corrupt_scale else self.args.out
        emit(out, card=self.card, **row)

    def guard(self, kernel: str, arm: str, work: Callable[[str, str], None]) -> None:
        log(f"start {self.card} {kernel} {arm}")
        if self.args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            if kernel == self.args.fail_arm:
                raise RuntimeError("failure injected by --fail-arm")
            work(kernel, arm)
        except Exception:
            self.crashed += 1
            traceback.print_exc()
            log(f"CRASHED {self.card} {kernel} {arm}")

    def verdict(self, kernel: str, arm: str, label: str, error: float) -> None:
        ok = error <= TOLERANCE if label == "experts" else error == 0
        self.checked += 1
        self.wrong += not ok
        detail = "identical" if error == 0 else f"max_rel_err={error:.5f}"
        log(f"{label} {kernel} {arm}: {'OK' if ok else 'WRONG'} {detail}")
        self.emit(kind="check", kernel=kernel, arm=arm, ok=ok, error=error)

    def check_experts(self, kernel: str, arm: str) -> None:
        experts = make_experts(self.sample, arm)
        batches = [make_inputs(m, m, self.device) for m in self.args.rows]
        expected = [reference(experts)(*batch) for batch in batches]
        if self.args.corrupt_scale:
            routed = int(batches[0][2][0, 0])
            experts.s1[routed] += 1
            experts.s2[routed] += 1
        run = KERNELS[kernel](experts)
        worst = 0.0
        for (x, weights, ids), want in zip(batches, expected):
            diff = run(x, weights, ids).float() - want
            errors = diff.norm(dim=1) / want.norm(dim=1)
            error = errors.nan_to_num(math.inf).max().item()
            log(f"{kernel} {arm} rows={len(x)} rel_err={error:.5f}")
            worst = max(worst, error)
        self.verdict(kernel, arm, "experts", worst)

    def time_experts(self, kernel: str, arm: str) -> None:
        run = KERNELS[kernel](make_experts(self.sample, arm))
        for rows in self.args.rows:
            sets = 2 if rows > 64 else 16
            batches = [
                make_inputs(rows, seed, self.device, busy_half=arm == "ep")
                for seed in range(sets)
            ]
            timing = time_graph([lambda b=b: run(*b) for b in batches])
            self.emit(kind="expert", kernel=kernel, arm=arm, rows=rows, **timing)

    def check_dense(self, kernel: str, name: str) -> None:
        tensor = name.removeprefix("shared_")
        weight, scale = quantize_mxfp8(
            self.sample[f"shared_experts.{tensor}.weight"],
            self.sample[f"shared_experts.{tensor}.qscale_weight"],
        )
        blocks = torch.exp2(scale.float() - 127).repeat_interleave(BLOCK, 1)
        want = (weight.float() * blocks).bfloat16()
        run = marlin_mxfp8(weight, scale)
        eye = torch.eye(weight.shape[1], dtype=torch.bfloat16, device=self.device)
        got = torch.cat([run(x, run.weight) for x in eye.split(512)]).T
        error = 0.0
        if not torch.equal(got, want):
            error = ((got.float() - want.float()).norm() / want.float().norm()).item()
            error = error or math.inf
        self.verdict(kernel, name, "dense", error)

    def time_dense(self, kernel: str, name: str) -> None:
        full_n, full_k, split, fmt = DENSE[name]
        for arm in ("half", "whole"):
            n = full_n // 2 if arm == "half" and split == "n" else full_n
            k = full_k // 2 if arm == "half" and split == "k" else full_k
            for form in dict.fromkeys((fmt, "bf16") if self.args.full else (fmt,)):
                weight = torch.randn(n, k, device=self.device, dtype=torch.bfloat16)
                run = F.linear
                if form == "mxfp8":
                    scale = torch.full(
                        (n, k // BLOCK), 127, dtype=torch.uint8, device=self.device
                    )
                    run = marlin_mxfp8(weight.to(torch.float8_e4m3fn), scale)
                    weight = run.weight
                copies = math.ceil(ROTATE_BYTES / weight.nbytes)
                weights = [weight.clone() for _ in range(copies)]
                for rows in self.args.rows:
                    x = torch.randn(rows, k, device=self.device, dtype=torch.bfloat16)
                    timing = time_graph([lambda w=w: run(x, w) for w in weights])
                    self.emit(
                        kind="dense",
                        kernel=form,
                        name=name,
                        arm=arm,
                        rows=rows,
                        **timing,
                    )

    def run(self) -> int:
        check = self.args.check
        for kernel in self.args.kernels:
            if kernel == "dense":
                for name in ("shared_w1", "shared_w2") if check else DENSE:
                    work = self.check_dense if check else self.time_dense
                    self.guard(kernel, name, work)
                continue
            for arm in self.args.arms:
                work = self.check_experts if check else self.time_experts
                self.guard(kernel, arm, work)
        if self.args.corrupt_scale:
            caught = self.checked > 0 and self.wrong == self.checked
            log(f"corrupted scale {'caught' if caught else 'MISSED'}")
            return 2 if caught and not self.crashed else 1
        return 1 if self.crashed else 2 if self.wrong else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="JSON lines file to append to")
    parser.add_argument("--gpu", type=int, choices=range(4), default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--kernels", nargs="+", choices=[*KERNELS, "dense"])
    parser.add_argument("--arms", nargs="+", choices=["half", "whole", "ep"])
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--corrupt-scale", action="store_true")
    parser.add_argument("--fail-arm", metavar="KERNEL")
    parser.add_argument(
        "--full", action="store_true", help="also time MXFP8 layers decoded to BF16"
    )
    args = parser.parse_args()
    if args.corrupt_scale and not args.check:
        parser.error("--corrupt-scale needs --check")
    args.arms = args.arms or ["half", "whole"]
    args.rows = args.rows or ([1, 2, 4, 512] if args.check else [3, 6])
    if args.device == "cpu":
        args.kernels = args.kernels or ["reference"]
        if not args.check:
            parser.error("--device cpu only supports --check")
    else:
        args.kernels = args.kernels or ["marlin", "humming"]
        if args.check and not args.corrupt_scale:
            args.kernels.append("dense")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    with torch.inference_mode():
        return Bench(args).run()


if __name__ == "__main__":
    sys.exit(main())
