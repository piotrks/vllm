# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 (trellis) quantization for dense linears, run by `exllamav3_ext`.

Only SM86/89 and the mul1 codebook are supported.
A linear is EXL3 iff the checkpoint holds `<module>.trellis`. Each checkpoint
tensor keeps its own suh/svh; shards of a merged layer that share a bitrate run
as one kernel call where `kernel_policy` allows it, else as one call per shard.
Tensor parallel slices whole 128-wide Hadamard blocks, as exllamav3's own TP:
column shards take trellis columns + svh, row shards take trellis rows + suh.
The lm_head is reconstructed to a bf16 weight at load, so it stays a plain head.
"""

import re
import sys
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    set_weight_attrs,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.transformers_utils.config import get_safetensors_params_metadata
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

_SHARD_ORDER = {"q": 0, "k": 1, "v": 2}
_TENSORS = ("trellis", "suh", "svh", "mul1")
_HAD_BLOCK = 128
_NCCL_SMS = 8
_MAX_FUSED = 4  # sources per exl3_gemm_multi call
_REBUILD_MIN_ROWS = 256  # from here, rebuilding the dense weight beats the tile GEMM


class KernelPolicy(NamedTuple):
    # Fewer rows may take the fp32 GEMV, which reads fp16 only and beats bf16 IO.
    bf16_min_rows: int
    moe_bf16: bool
    # One exl3_gemm_multi per merged layer, at any row count.
    fuse: bool


# Per (major, minor), from GPU A/B benches. Other archs cast to fp16, unfused.
_POLICY = {(8, 6): KernelPolicy(5, True, True), (8, 9): KernelPolicy(5, True, True)}
_DEFAULT_POLICY = KernelPolicy(sys.maxsize, False, False)
_TILE = 16
# Per tensor: (dim, elements per index) on the input and the output side.
_IN_DIM = {"trellis": (0, _TILE), "suh": (0, 1)}
_OUT_DIM = {"trellis": (1, _TILE), "svh": (0, 1)}


def _module_key(name: str) -> str:
    """Make checkpoint and vLLM module names comparable."""
    parts = name.split(".")
    if "layers" in parts:
        tail = ".".join(parts[parts.index("layers") :])
        return f"mtp.{tail}" if "mtp" in parts else tail
    return re.sub(r"^((model|language_model)\.)+", "", name)


def _shard_indices(shard_id) -> list[int]:
    if shard_id is None:
        return [0]
    if isinstance(shard_id, str):
        return [_SHARD_ORDER[shard_id]]
    return list(shard_id) if isinstance(shard_id, tuple) else [shard_id]


def _shard_order(shard_id) -> int:
    return _shard_indices(shard_id)[0]


def _rank_slice(
    w: torch.Tensor,
    dim: int,
    unit: int,
    local_sizes: list[int],
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """This rank's part of `w` along `dim`, `w` being the full checkpoint tensor
    of consecutive sub-shards whose local sizes are `local_sizes`.

    A sub-shard is full / local times its local size; rank r owns slot
    r * (full / local) // tp_size, which also covers replicated KV heads.
    """
    full, local = w.shape[dim] * unit, sum(local_sizes)
    if full == local:
        return w
    if full % local:
        raise ValueError(f"EXL3 tensor of size {full} has no shard of size {local}")
    ratio = full // local
    slot = tp_rank * ratio // tp_size
    pieces, offset = [], 0
    for size in local_sizes:
        start = offset + slot * size
        pieces.append(w.narrow(dim, start // unit, size // unit))
        offset += size * ratio
    return torch.cat(pieces, dim)


def _check_tp_alignment(
    input_size: int,
    input_size_per_partition: int,
    output_size: int,
    output_partition_sizes: list[int],
) -> None:
    split = [] if input_size == input_size_per_partition else [input_size_per_partition]
    if sum(output_partition_sizes) != output_size:
        split += output_partition_sizes
    if any(size % _HAD_BLOCK for size in split):
        raise NotImplementedError(
            f"EXL3 tensor parallel needs shards that are multiples of {_HAD_BLOCK}, "
            f"got {split}"
        )


@dataclass
class Exl3Part:
    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    K: int
    mul1: torch.Tensor


def kernel_policy(device: torch.device) -> KernelPolicy:
    """How to call the ext kernels on device's arch."""
    try:
        import exllamav3_ext as ext
    except ImportError:
        return _DEFAULT_POLICY
    if device.type != "cuda" or not getattr(ext, "HAS_BF16_IO", False):
        return _DEFAULT_POLICY
    policy = _POLICY.get(torch.cuda.get_device_capability(device), _DEFAULT_POLICY)
    return policy._replace(fuse=policy.fuse and hasattr(ext, "exl3_gemm_multi"))


def _can_fuse(parts: list[Exl3Part]) -> bool:
    return (
        1 < len(parts) <= _MAX_FUSED
        and len({p.K for p in parts}) == 1
        and not any(p.svh.numel() % _HAD_BLOCK for p in parts)
    )


def _fuse(parts: list[Exl3Part]) -> Exl3Part:
    """One dense trellis for all parts, with one suh row per part."""
    return Exl3Part(
        torch.cat([p.trellis for p in parts], 1),
        torch.cat([p.suh for p in parts]),
        torch.cat([p.svh for p in parts]),
        parts[0].K,
        parts[0].mul1,
    )


def _rebuild_gemm(x, trellis, suh, svh, fused_widths) -> torch.Tensor:
    """Per source: rebuild the fp16 weight, multiply into its output columns."""
    import exllamav3_ext as ext

    if fused_widths:
        n0s = [sum(fused_widths[:i]) for i in range(len(fused_widths))]
        us = suh[0].view(len(fused_widths), -1)
        srcs = [(trellis[0], u, svh[0], a, n) for u, a, n in zip(us, n0s, fused_widths)]
    else:
        srcs = [(t, u, v, 0, v.numel()) for t, u, v in zip(trellis, suh, svh)]
    xh = x.to(torch.float16)
    y = xh.new_empty(xh.shape[0], sum(src[4] for src in srcs))
    col = 0
    for t, u, v, n0, n in srcs:
        w = xh.new_empty(u.numel(), n)
        ext.reconstruct_had_slice(w, t, u, v[n0:], t.shape[-1] // 16, False, True, n0)
        ext.hgemm_recon(xh, w, y[:, col : col + n])
        del w  # free it before the next source allocates
        col += n
    return y.to(x.dtype)


def _exl3_gemm(
    x: torch.Tensor,
    trellis: list[torch.Tensor],
    suh: list[torch.Tensor],
    svh: list[torch.Tensor],
    bf16_min_rows: int,
    fused_widths: list[int],
) -> torch.Tensor:
    """Concatenated outputs of every part, in x.dtype.

    `fused_widths`: output widths of the sources in a single `_fuse`d part.
    """
    import exllamav3_ext as ext

    if x.shape[0] >= _REBUILD_MIN_ROWS:
        return _rebuild_gemm(x, trellis, suh, svh, fused_widths)
    # The tile GEMM needs its whole grid co-resident; leave SMs for NCCL kernels.
    sms = ext.g_get_num_sms(x.device.index) - _NCCL_SMS
    bf16 = x.dtype == torch.bfloat16 and x.shape[0] >= bf16_min_rows
    xa = x if bf16 else x.to(torch.float16)
    if fused_widths:
        y = xa.new_empty(xa.shape[0], svh[0].numel())
        xh = xa.new_empty(len(fused_widths), *xa.shape)
        ext.exl3_gemm_multi(
            xa, trellis[0], y, suh[0], xh, svh[0], fused_widths, False, True, sms
        )
        return y.to(x.dtype)
    outs = []
    for t, u, v in zip(trellis, suh, svh):
        outs.append(xa.new_empty(xa.shape[0], v.numel()))
        ext.exl3_gemm(xa, t, outs[-1], u, torch.empty_like(xa), v, -1, False, True, sms)
    return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)).to(x.dtype)


def _exl3_gemm_fake(
    x: torch.Tensor,
    trellis: list[torch.Tensor],
    suh: list[torch.Tensor],
    svh: list[torch.Tensor],
    bf16_min_rows: int,
    fused_widths: list[int],
) -> torch.Tensor:
    return x.new_empty(x.shape[0], sum(v.numel() for v in svh))


direct_register_custom_op("exl3_gemm", _exl3_gemm, fake_impl=_exl3_gemm_fake)
exl3_gemm = eager_bypass_custom_op("exl3_gemm", _exl3_gemm)


def _register_stash(layer: torch.nn.Module, tp_split: bool = False) -> None:
    """Add empty params that collect the checkpoint tensors per shard id.

    With `tp_split`, each tensor keeps only this rank's slice; the layer must
    hold `exl3_input_size` and `exl3_output_sizes` (local sizes). The loaders
    capture plain values, not `layer`: a cycle would keep a dropped layer alive.
    """
    if tp_split:
        tp = (layer.tp_rank, layer.tp_size)
        in_size, out_sizes = layer.exl3_input_size, layer.exl3_output_sizes
    for name in _TENSORS:
        param = Parameter(torch.empty(0), requires_grad=False)
        shards: dict = {}

        def weight_loader(param, w, shard_id=None, shards=shards, name=name):
            if tp_split and name in _IN_DIM:
                w = _rank_slice(w, *_IN_DIM[name], [in_size], *tp)
            if tp_split and name in _OUT_DIM:
                sizes = [out_sizes[i] for i in _shard_indices(shard_id)]
                w = _rank_slice(w, *_OUT_DIM[name], sizes, *tp)
            shards[shard_id] = w

        set_weight_attrs(param, {"weight_loader": weight_loader, "shards": shards})
        layer.register_parameter(name, param)


def _pop_parts(layer: torch.nn.Module) -> list[Exl3Part]:
    """Turn the stashed tensors into per-shard parts, ordered by shard id."""
    loaded = {n: getattr(layer, n).shards for n in _TENSORS}

    def to_gpu(t: torch.Tensor) -> torch.Tensor:
        return t.cuda() if t.is_cpu and torch.cuda.is_available() else t

    parts = [
        Exl3Part(
            to_gpu(loaded["trellis"][sid]),
            to_gpu(loaded["suh"][sid]),
            to_gpu(loaded["svh"][sid]),
            loaded["trellis"][sid].shape[-1] // 16,
            to_gpu(loaded["mul1"][sid]),
        )
        for sid in sorted(loaded["trellis"], key=_shard_order)
    ]
    for n in _TENSORS:
        loaded[n].clear()  # the reload metadata holds it too
        delattr(layer, n)
    return parts


class Exl3Config(QuantizationConfig):
    def __init__(self, quantized_modules: set[str] = frozenset()) -> None:
        super().__init__()
        # Same name and dict shape as other quant configs: the MTP draft setup
        # re-indexes its `mtp.layers.<i>` keys to the draft layer indices.
        self.quantized_layers = {_module_key(m): {} for m in quantized_modules}

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 86

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Config":
        return cls()

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        metadata = get_safetensors_params_metadata(model_name, revision=revision)
        self.quantized_layers = {
            _module_key(name.removesuffix(".trellis")): {}
            for name in metadata
            if name.endswith(".trellis")
        }

    def _is_quantized(self, prefix: str) -> bool:
        proj = prefix.rsplit(".", 1)[-1]
        shards = self.packed_modules_mapping.get(proj)
        names = [prefix.replace(proj, s) for s in shards] if shards else [prefix]
        found = [_module_key(n) in self.quantized_layers for n in names]
        if any(found) and not all(found):
            raise ValueError(f"EXL3: shards of {prefix} are only partly quantized")
        return all(found)

    def tp_shard_alignment(self, layer_name: str) -> int | None:
        return _HAD_BLOCK if self._is_quantized(layer_name) else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            experts = prefix[: prefix.rindex("experts") + len("experts")]
            if not self._is_quantized(f"{experts}.0.gate_proj"):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            from .exl3_moe import Exl3MoEMethod

            return Exl3MoEMethod(self, layer.moe_config)
        if not isinstance(layer, LinearBase | ParallelLMHead):
            return None
        if isinstance(layer, ParallelLMHead):
            if self._is_quantized(prefix):
                return Exl3LMHeadMethod()
            return UnquantizedEmbeddingMethod()
        if self._is_quantized(prefix):
            return Exl3LinearMethod(self)
        return UnquantizedLinearMethod()


class Exl3LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: Exl3Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        _check_tp_alignment(
            input_size, input_size_per_partition, output_size, output_partition_sizes
        )
        layer.exl3_input_size = input_size_per_partition
        layer.exl3_output_sizes = output_partition_sizes
        _register_stash(layer, tp_split=True)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        parts = _pop_parts(layer)
        widths = [p.svh.numel() for p in parts]
        if sum(widths) != sum(layer.exl3_output_sizes):
            raise ValueError("EXL3 shard sizes do not match the layer output size")
        policy = kernel_policy(parts[0].trellis.device)
        fuse = policy.fuse and _can_fuse(parts)
        layer.exl3_parts = [_fuse(parts)] if fuse else parts
        layer.exl3_args = [
            *([getattr(p, n) for p in layer.exl3_parts] for n in _TENSORS[:3]),
            0 if fuse else policy.bf16_min_rows,
            widths if fuse else [],
        ]

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        out = exl3_gemm(x2, *layer.exl3_args)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], -1)


class Exl3LMHeadMethod(UnquantizedEmbeddingMethod):
    """Loads `lm_head.trellis` and reconstructs this rank's vocab rows to a
    plain bf16 head weight (the Hadamard blocks that cover them, then a cut)."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        # Empty until load: the checkpoint has no `lm_head.weight`.
        layer.register_parameter(
            "weight", Parameter(torch.empty(0, dtype=params_dtype), requires_grad=False)
        )
        layer.exl3_output_size = sum(output_partition_sizes)
        _register_stash(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        import exllamav3_ext as ext

        (part,) = _pop_parts(layer)
        vocab = layer.shard_indices
        start, end = vocab.org_vocab_start_index, vocab.org_vocab_end_index
        lo = start // _HAD_BLOCK * _HAD_BLOCK
        hi = min(-(-end // _HAD_BLOCK) * _HAD_BLOCK, part.svh.numel())
        dev = part.trellis.device
        w = torch.empty(part.suh.numel(), hi - lo, dtype=torch.float16, device=dev)
        ext.reconstruct_had_slice(
            w, part.trellis, part.suh, part.svh[lo:], part.K, False, True, lo
        )
        weight = torch.zeros(
            layer.exl3_output_size, w.shape[0], dtype=layer.weight.dtype, device=dev
        )
        weight[: end - start] = w.t()[start - lo : end - lo]
        layer.weight = Parameter(weight, requires_grad=False)
        super().process_weights_after_loading(layer)
