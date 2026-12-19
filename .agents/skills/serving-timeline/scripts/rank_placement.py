# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Show what every GPU rank of a running vLLM server holds, in tables for an agent.

Prints Markdown, and keeps it in <out>/placement.md:
- GPU memory per rank: weights, draft weights, KV cache, other tensors, free
- layers: which rank holds each one, what it is made of, weights and KV cache
- experts: how many each rank holds, and the size of one
- tensor groups: dtype, shape, kernel, tensors and GiB per rank
<out>/tensors.tsv has one line per tensor, to grep.

Sizes come from the live tensors, after loading, packing and splitting over ranks.

1. Start the server with this class in every worker, on a local address only:
    PYTHONPATH=<folder of this file> VLLM_SERVER_DEV_MODE=1 vllm serve <model> \
        --host 127.0.0.1 --worker-extension-cls rank_placement.RankPlacement
2. Read it, best after the server has seen its full load once:
    python rank_placement.py http://127.0.0.1:8000 --out <dir>
"""

import argparse
import gc
import json
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import regex as re
import torch

GIB = 2**30
LAYER = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")


def tensors_in(value: object, name: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    """Find the tensors in nested dicts, lists and tuples."""
    if isinstance(value, torch.Tensor):
        yield name, value
    elif isinstance(value, dict | list | tuple):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from tensors_in(item, f"{name}.{key}" if name else str(key))


def kernel_of(module: torch.nn.Module) -> str:
    """Name what runs a module's weights: its kernel, else its quantization method."""
    for attribute in ("quant_method", "_quant_method"):
        method = getattr(module, attribute, None)
        if method is None:
            continue
        method = getattr(method, "fa_quant_method", None) or method
        names = [type(value).__name__ for value in vars(method).values()]
        kernels = [name for name in names if name.endswith("Kernel")]
        return ", ".join(kernels) or type(method).__name__
    return ""


def module_tensors(
    model: torch.nn.Module,
) -> Iterator[tuple[str, torch.Tensor, dict]]:
    """Yield every tensor of a model, with its module's class, kernel and experts."""
    for path, module in model.named_modules():
        held = {
            **{k: v for k, v in vars(module).items() if not k.startswith("_")},
            **module._parameters,
            **module._buffers,
        }
        info = {"class": type(module).__name__, "kernel": kernel_of(module)}
        for field in ("local_num_experts", "global_num_experts"):
            count = getattr(module, field, None)
            if isinstance(count, int):
                info[field] = count
        for name, tensor in tensors_in(held):
            yield f"{path}.{name}" if path else name, tensor, info


class RankPlacement:
    """Worker extension: adds one call to every worker of the server."""

    def rank_placement(self) -> dict:
        """List the tensors on this rank's GPU, each block of memory once."""
        runner = self.model_runner
        device = self.device
        rows: list[dict] = []
        seen: dict[int, dict] = {}
        segments = [
            range(segment["address"], segment["address"] + segment["total_size"])
            for segment in torch.cuda.memory_snapshot()
        ]

        def add(owner: str, name: str, tensor: torch.Tensor, info: dict) -> None:
            if tensor.device != device or tensor.is_meta:
                return
            try:
                storage = tensor.untyped_storage()
            except NotImplementedError:
                return
            if not storage.nbytes():
                return
            if storage.data_ptr() in seen:
                first = seen[storage.data_ptr()]
                if first["owner"] == owner != "other":
                    first["also"].append(name)
                return
            row = {
                "owner": owner,
                "name": name,
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "bytes": storage.nbytes(),
                "from_torch": any(storage.data_ptr() in part for part in segments),
                "also": [],
                **info,
            }
            seen[storage.data_ptr()] = row
            rows.append(row)

        kv_caches = getattr(runner, "kv_caches_by_layer", None)
        for name, tensor in tensors_in(kv_caches or getattr(runner, "kv_caches", [])):
            add("kv", name, tensor, {})
        draft = self.get_draft_model() if hasattr(self, "get_draft_model") else None
        for owner, model in (("weights", self.get_model()), ("draft", draft)):
            if model is not None:
                for name, tensor, info in module_tensors(model):
                    add(owner, name, tensor, info)
        for item in gc.get_objects():
            if issubclass(type(item), torch.Tensor):
                shape = "x".join(map(str, item.shape))
                add("other", f"{shape or 'scalar'}", item, {})

        free, total = torch.accelerator.get_memory_info(device)
        return {
            "rank": self.rank,
            "gpu": torch.cuda.get_device_name(device),
            "total": total,
            "free": free,
            "reserved": torch.accelerator.memory_reserved(device),
            "allocated": torch.accelerator.memory_allocated(device),
            "rows": rows,
        }


def gib(size: float) -> str:
    return f"{size / GIB:.3f}".rstrip("0").rstrip(".") or "0"


def table(header: list[str], rows: Iterable[Iterable]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines] + [""]


def spans(numbers: Iterable[int]) -> str:
    """Write 0,1,2,5 as 0-2,5."""
    parts: list[list[int]] = []
    for number in sorted(set(numbers)):
        if parts and number == parts[-1][1] + 1:
            parts[-1][1] = number
        else:
            parts.append([number, number])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def layer_of(name: str) -> int | None:
    match = LAYER.search(name)
    return int(match[1]) if match else None


def memory_table(ranks: list[dict]) -> list[str]:
    rows = []
    for rank in ranks:
        size: dict[str, int] = defaultdict(int)
        for row in rank["rows"]:
            size[row["owner"]] += row["bytes"]
        # The KV cache can be mapped past torch, which then doesn't count it.
        in_torch = sum(row["bytes"] for row in rank["rows"] if row["from_torch"])
        past_torch = sum(size.values()) - in_torch
        rows.append(
            [
                f"r{rank['rank']} {rank['gpu']}",
                *(gib(size[owner]) for owner in ("weights", "draft", "kv", "other")),
                gib(rank["allocated"] - in_torch),
                gib(rank["reserved"] - rank["allocated"]),
                gib(rank["total"] - rank["free"] - rank["reserved"] - past_torch),
                gib(rank["free"]),
                gib(rank["total"]),
            ]
        )
    header = "rank,weights,draft,KV cache,other tensors,unnamed,torch spare"
    return [
        "## GPU memory, GiB",
        "",
        (
            "Columns before `total` add up to it. unnamed: allocated by torch, but "
            "no tensor found. torch spare: reserved by torch, unused now; peaks "
            "and graphs need it. outside torch: CUDA contexts, NCCL, other "
            "processes."
        ),
        "",
        *table([*header.split(","), "outside torch", "free", "total"], rows),
    ]


def layer_table(ranks: list[dict]) -> list[str]:
    layers: dict[tuple, dict] = {}
    for rank in ranks:
        for row in rank["rows"]:
            for name in (row["name"], *row["also"]):
                index = layer_of(name)
                if index is None or row["owner"] not in ("weights", "draft", "kv"):
                    continue
                # A draft layer's cache has the draft layer's name, not its owner.
                key = ("kv" if row["owner"] == "kv" else row["owner"], index)
                layer = layers.setdefault(
                    key, {"ranks": set(), "bytes": defaultdict(int), "parts": {}}
                )
                layer["ranks"].add(rank["rank"])
                if name == row["name"]:
                    layer["bytes"][rank["rank"]] += row["bytes"]
                if "class" in row:
                    layer["parts"][row["class"]] = None
    merged: dict[tuple, list[int]] = defaultdict(list)
    for (owner, index), layer in layers.items():
        if owner == "kv":
            continue
        cache = layers.get(("kv", index)) if owner == "weights" else None
        merged[
            owner,
            " ".join(f"r{r}" for r in sorted(layer["ranks"])),
            ", ".join(layer["parts"]),
            gib(max(layer["bytes"].values())),
            gib(max(cache["bytes"].values(), default=0)) if cache else "0",
        ].append(index)
    rows = sorted(
        ([key[0], spans(found), len(found), *key[1:]] for key, found in merged.items()),
        key=lambda row: (row[0] != "weights", row[3], -row[2]),
    )
    return [
        "## Layers",
        "",
        (
            "Equal layers share a line. GiB is for one layer on one rank. KV cache "
            "memory shared by several layers counts at the first one."
        ),
        "",
        *table(
            ["model", "layers", "count", "ranks", "made of", "weights GiB", "KV GiB"],
            rows,
        ),
    ]


def expert_table(ranks: list[dict]) -> list[str]:
    found: dict[tuple, list] = defaultdict(lambda: [set(), 0])
    for rank in ranks:
        for row in rank["rows"]:
            if not row.get("local_num_experts"):
                continue
            key = (
                row["owner"],
                rank["rank"],
                row["class"],
                row["kernel"],
                row["local_num_experts"],
                row.get("global_num_experts", "?"),
            )
            found[key][0].add(layer_of(row["name"]))
            found[key][1] += row["bytes"]
    if not found:
        return []
    rows = []
    for (owner, rank, kind, kernel, local, total), (layers, size) in found.items():
        known = [layer for layer in layers if layer is not None]
        rows.append(
            [
                owner,
                f"r{rank}",
                spans(known) or "-",
                len(layers),
                f"{local} of {total}",
                f"{size / len(layers) / local / 2**20:.3f}",
                gib(size),
                kind,
                kernel,
            ]
        )
    header = "model,rank,layers,count,experts here,MiB per expert here,GiB,class,kernel"
    return [
        "## Experts",
        "",
        (
            "All experts on every rank: each rank holds a slice of each expert. Fewer: "
            "whole experts are divided over the ranks."
        ),
        "",
        *table(header.split(","), rows),
    ]


def group_table(ranks: list[dict], top: int) -> list[str]:
    groups: dict[tuple, dict] = {}
    for rank in ranks:
        for row in rank["rows"]:
            name = re.sub(r"\.\d+(?=\.|$)", ".N", row["name"])
            if row["owner"] == "kv":
                name = re.sub(r"^\d+|(?<=\.)\d+", "N", row["name"])
            shape = "x".join(map(str, row["shape"])) or "scalar"
            key = (row["owner"], name, row["dtype"], shape, row.get("kernel", ""))
            group = groups.setdefault(key, defaultdict(lambda: [0, 0]))
            group[rank["rank"]][0] += 1
            group[rank["rank"]][1] += row["bytes"]
    numbers = [rank["rank"] for rank in ranks]
    ordered = sorted(
        groups.items(), key=lambda item: -sum(size for _, size in item[1].values())
    )
    rows = [
        [
            *key,
            *(group[r][0] for r in numbers),
            *(gib(group[r][1]) for r in numbers),
        ]
        for key, group in ordered[:top]
    ]
    if rest := ordered[top:]:
        sums = [[sum(g[r][i] for _, g in rest) for r in numbers] for i in (0, 1)]
        rows.append(["", f"{len(rest)} more", "", "", "", *sums[0], *map(gib, sums[1])])
    sums = [[sum(g[r][i] for g in groups.values()) for r in numbers] for i in (0, 1)]
    rows.append(["", "sum", "", "", "", *sums[0], *map(gib, sums[1])])
    return [
        "## Tensor groups",
        "",
        "Biggest first. Shapes are as stored on the GPU, after packing.",
        "",
        *table(
            [
                *["owner", "name", "dtype", "shape of one", "kernel"],
                *(f"r{r} tensors" for r in numbers),
                *(f"r{r} GiB" for r in numbers),
            ],
            rows,
        ),
    ]


def fetch(url: str, timeout: float) -> list[dict]:
    request = urllib.request.Request(
        f"{url.rstrip('/')}/collective_rpc",
        data=json.dumps({"method": "rank_placement"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["results"]


def report(ranks: list[dict], out: Path, top: int) -> str:
    out.mkdir(parents=True, exist_ok=True)
    ranks = sorted(ranks, key=lambda rank: rank["rank"])
    with (out / "tensors.tsv").open("w") as f:
        f.write("rank\towner\tname\tdtype\tshape\tMiB\tclass\tkernel\talso\n")
        for rank in ranks:
            for row in rank["rows"]:
                shape = "x".join(map(str, row["shape"])) or "scalar"
                fields = [f"r{rank['rank']}", row["owner"], row["name"], row["dtype"]]
                fields += [shape, f"{row['bytes'] / 2**20:.4f}"]
                fields += [row.get("class", ""), row.get("kernel", "")]
                f.write("\t".join([*fields, " ".join(row["also"])]) + "\n")
    lines = [
        *memory_table(ranks),
        *layer_table(ranks),
        *expert_table(ranks),
        *group_table(ranks, top),
    ]
    text = "\n".join(lines)
    (out / "placement.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url", help="address of the server")
    parser.add_argument("--out", type=Path, required=True, help="folder for the files")
    parser.add_argument("--top", type=int, default=40, help="tensor groups to show")
    parser.add_argument("--timeout", type=float, default=60, help="seconds to wait")
    args = parser.parse_args()
    print(report(fetch(args.url, args.timeout), args.out, args.top))


if __name__ == "__main__":
    main()
