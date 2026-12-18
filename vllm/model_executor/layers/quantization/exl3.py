# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 (trellis) quantization for dense linears, run by `exllamav3_ext`.

Only SM86/89 with tensor_parallel_size == 1 and the mul1 codebook are supported.
A linear is EXL3 iff the checkpoint holds `<module>.trellis`. Each checkpoint
tensor keeps its own suh/svh, so a merged layer runs one kernel call per shard.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe import RoutedExperts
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

_SHARD_ORDER = {"q": 0, "k": 1, "v": 2}
_TENSORS = ("trellis", "suh", "svh", "mul1")


def _module_key(name: str) -> str:
    """Make checkpoint and vLLM module names comparable."""
    parts = name.split(".")
    if "layers" in parts:
        tail = ".".join(parts[parts.index("layers") :])
        return f"mtp.{tail}" if "mtp" in parts else tail
    for prefix in ("model.language_model.", "model."):
        name = name.removeprefix(prefix)
    return name


def _shard_order(shard_id) -> int:
    if shard_id is None:
        return 0
    if isinstance(shard_id, str):
        return _SHARD_ORDER[shard_id]
    return shard_id[0] if isinstance(shard_id, tuple) else shard_id


@dataclass
class Exl3Part:
    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    K: int
    mul1: torch.Tensor


class Exl3Config(QuantizationConfig):
    def __init__(self, quantized_modules: set[str] = frozenset()) -> None:
        super().__init__()
        self.quantized_modules = {_module_key(m) for m in quantized_modules}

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
        self.quantized_modules = {
            _module_key(name.removesuffix(".trellis"))
            for name in metadata
            if name.endswith(".trellis")
        }

    def _is_quantized(self, prefix: str) -> bool:
        proj = prefix.rsplit(".", 1)[-1]
        shards = self.packed_modules_mapping.get(proj)
        names = [prefix.replace(proj, s) for s in shards] if shards else [prefix]
        found = [_module_key(n) in self.quantized_modules for n in names]
        if any(found) and not all(found):
            raise ValueError(f"EXL3: shards of {prefix} are only partly quantized")
        return all(found)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            raise NotImplementedError("EXL3 routed experts are not supported yet")
        if not isinstance(layer, LinearBase | ParallelLMHead):
            return None
        if self._is_quantized(prefix):
            return Exl3LinearMethod(self)
        if isinstance(layer, ParallelLMHead):
            return UnquantizedEmbeddingMethod()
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
        if input_size != input_size_per_partition or output_size != sum(
            output_partition_sizes
        ):
            raise NotImplementedError("EXL3 supports tensor_parallel_size == 1 only")
        layer.exl3_output_size = output_size
        for name in _TENSORS:
            param = Parameter(torch.empty(0), requires_grad=False)
            shards: dict = {}

            def weight_loader(param, w, shard_id=None, shards=shards):
                shards[shard_id] = w

            set_weight_attrs(param, {"weight_loader": weight_loader, "shards": shards})
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        loaded = {n: getattr(layer, n).shards for n in _TENSORS}
        parts = []
        for sid in sorted(loaded["trellis"], key=_shard_order):
            trellis = loaded["trellis"][sid]
            parts.append(
                Exl3Part(
                    trellis.cuda()
                    if trellis.is_cpu and torch.cuda.is_available()
                    else trellis,
                    loaded["suh"][sid],
                    loaded["svh"][sid],
                    trellis.shape[-1] // 16,
                    loaded["mul1"][sid],
                )
            )
        if sum(p.svh.numel() for p in parts) != layer.exl3_output_size:
            raise ValueError("EXL3 shard sizes do not match the layer output size")
        for n in _TENSORS:
            delattr(layer, n)
        layer.exl3_parts = parts

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import exllamav3_ext as ext

        x16 = x.reshape(-1, x.shape[-1]).to(torch.float16).contiguous()
        xh = torch.empty_like(x16)
        outs = []
        for p in layer.exl3_parts:
            y = torch.empty(
                x16.shape[0], p.svh.numel(), dtype=torch.float16, device=x.device
            )
            ext.exl3_gemm(x16, p.trellis, y, p.suh, xh, p.svh, -1, False, True, 0)
            outs.append(y)
        out = torch.cat(outs, dim=-1).to(x.dtype)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], -1)
