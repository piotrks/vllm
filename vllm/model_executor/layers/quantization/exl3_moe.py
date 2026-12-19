# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 routed experts, run by `exllamav3_ext.exl3_moe`.

Same limits as `exl3.py`: SM86/89, mul1 codebook. Experts are never cut:
TP > 1 needs expert parallel, where each rank holds whole experts.
Each expert keeps its own tensors; the kernel reads them through pointer tables.
"""

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import set_weight_attrs
from vllm.model_executor.layers.quantization.exl3 import Exl3Config, kernel_policy

_TENSORS = ("trellis", "suh", "svh", "mul1")
_PROJ = {"w1": "gate", "w3": "up", "w2": "down"}
_ROW_CAP = 2048  # rows per expert the kernel's temp buffers hold
# (count_lo, count_hi, m_tile): row tile by rows per expert, each count once
_ROW_TIERS = ((1, 16, 16), (17, 32, 32), (33, _ROW_CAP, 64))
_ACT_SILU = 0
_COOP_ROWS = 32  # token rows the fused decode kernel takes (exllamav3 MAX_BSZN)
_COOP_SLOTS = 256  # (token, expert) slots the decode kernel's scratch holds
_temps: dict[tuple, tuple[torch.Tensor, ...]] = {}
_coop_scratch: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _get_temps(device, hidden: int, inter: int) -> tuple[torch.Tensor, ...]:
    import exllamav3_ext as ext

    conc = max(1, int(ext.exl3_moe_max_concurrency(device.index or 0)))
    key = (device, hidden, inter, conc)
    if key not in _temps:
        _temps[key] = tuple(
            torch.empty(conc, _ROW_CAP, dim, dtype=torch.float16, device=device)
            for dim in (hidden, hidden, inter, inter)
        )
    return _temps[key]


def _get_coop_scratch(device, hidden: int, dims: tuple, topk: int):
    """Scratch of `exl3_moe_coop`, shared by every layer of a device (they run in
    sequence). Counters are zeroed once: the kernels reset them after each call."""
    key = (device, hidden, dims, topk)
    if key not in _coop_scratch:
        hi, inter, ho = dims
        rows = min(_COOP_ROWS, _COOP_SLOTS // topk)
        slots = rows * topk
        half, f32 = torch.float16, torch.float32
        ctr_len = slots * (inter // 128) + rows * (ho // 128) + 2 + (slots + 1) + slots
        _coop_scratch[key] = (
            *(torch.empty(slots, d, dtype=half, device=device) for d in (hi, hi)),
            *(torch.empty(slots, d, dtype=half, device=device) for d in (inter,) * 3),
            torch.empty(slots, ho, dtype=f32, device=device),
            torch.zeros(ctr_len, dtype=torch.int32, device=device),
            torch.empty(rows, hidden, dtype=f32, device=device),
        )
    return _coop_scratch[key]


class Exl3MoEMethod(FusedMoEMethodBase):
    # The MoE grid spins on group barriers; overlapping it with the EXL3
    # shared-expert GEMM on the aux stream hangs decode.
    allows_shared_experts_stream = False

    def __init__(self, quant_config: Exl3Config, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        if moe.tp_size != 1:
            raise NotImplementedError(
                "EXL3 MoE does not split experts: use --enable-expert-parallel"
            )
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.exl3_hidden = hidden_size
        layer.exl3_inter = intermediate_size_per_partition
        # experts[local_id][(proj, tensor)]
        layer.exl3_experts = [{} for _ in range(num_experts)]

        def weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
        ):
            local = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local == -1:
                return False if return_success else None
            layer.exl3_experts[local][_PROJ[shard_id], param.exl3_tensor] = (
                loaded_weight
            )
            return True if return_success else None

        for prefix in ("w13", "w2"):
            for name in _TENSORS:
                param = Parameter(torch.empty(0), requires_grad=False)
                set_weight_attrs(
                    param, {"weight_loader": weight_loader, "exl3_tensor": name}
                )
                layer.register_parameter(f"{prefix}_{name}", param)

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        use_cuda = torch.cuda.is_available()
        ptrs = {}
        ks = {}
        experts = layer.exl3_experts
        for proj in _PROJ.values():
            for i, expert in enumerate(experts):
                for name in _TENSORS[:3]:
                    if (proj, name) not in expert:
                        raise ValueError(f"EXL3: expert {i} lacks {proj}.{name}")
            if any(int(e.pop((proj, "mul1"))) == 0 for e in experts):
                raise NotImplementedError("EXL3 MoE supports the mul1 codebook only")
            ks[proj] = {e[proj, "trellis"].shape[-1] // 16 for e in experts}
            if len(ks[proj]) != 1:
                raise NotImplementedError(f"EXL3 {proj}: experts differ in bitrate")
            for name in _TENSORS[:3]:
                # One allocation per (proj, name) keeps the GPU heap unfragmented
                stacked = torch.stack([e.pop((proj, name)) for e in experts])
                if use_cuda and stacked.is_cpu:
                    stacked = stacked.cuda()
                for e, t in zip(experts, stacked):
                    e[proj, name] = t
                ptrs[proj, name] = torch.tensor(
                    [t.data_ptr() for t in stacked],
                    dtype=torch.int64,
                    device=stacked.device,
                )
        for name in _TENSORS:
            for prefix in ("w13", "w2"):
                delattr(layer, f"{prefix}_{name}")
        projs = ("gate", "up", "down")
        layer.exl3_ptrs = [ptrs[p, n] for p in projs for n in _TENSORS[:3]]
        layer.exl3_ks = [float(ks[p].pop()) for p in projs]
        first = layer.exl3_experts[0]
        layer.exl3_dims = (
            first["gate", "trellis"].shape[0] * 16,
            first["up", "trellis"].shape[1] * 16,
            first["down", "trellis"].shape[1] * 16,
        )
        layer.exl3_range = self._local_range(layer)
        layer.exl3_bf16_io = kernel_policy(first["gate", "trellis"].device).moe_bf16

    @staticmethod
    def _local_range(layer: torch.nn.Module) -> tuple[int, int] | None:
        """Global expert range [lo, hi) the kernel maps to local ids by `id - lo`;
        None when this rank's experts are not that (e.g. round-robin placement)."""
        if layer.expert_map is None:
            return 0, len(layer.exl3_experts)
        local = (layer.expert_map >= 0).nonzero().flatten()
        lo = int(local[0])
        if layer.expert_map[lo : lo + len(local)].tolist() != list(range(len(local))):
            return None
        return lo, lo + len(local)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
    ) -> torch.Tensor:
        import exllamav3_ext as ext

        assert not layer.apply_router_weight_on_input
        n = len(layer.exl3_experts)
        tokens, hidden = x.shape
        topk = topk_ids.shape[-1]
        rows = tokens * topk
        dev = x.device
        if layer.exl3_range and tokens <= min(_COOP_ROWS, _COOP_SLOTS // topk):
            return self._apply_coop(layer, x, topk_weights, topk_ids)
        ids = topk_ids.reshape(-1).long()
        if layer.expert_map is not None:
            ids = torch.where(ids < 0, ids, layer.expert_map[ids.clamp(min=0)])
        local = torch.where((ids < 0) | (ids >= n), n, ids)  # n = not local
        order = local.argsort()
        pick = order  # flat (token, k) index of each sorted row
        key = local[order]
        tok = order // topk
        wgt = topk_weights.reshape(-1).to(torch.float16)[order]
        tiles = -(-tokens // _ROW_CAP)  # an expert gets <= 1 row per token
        if tiles > 1:
            # Tile t = rows _ROW_CAP*t.. of each expert; sort by (tile, expert).
            count = torch.zeros(n + 1, dtype=torch.long, device=dev)
            count.scatter_add_(0, local, torch.ones_like(local))
            rank = torch.arange(rows, device=dev) - (count.cumsum(0) - count)[key]
            rank = torch.where(key == n, 0, rank)  # padding stays in tile 0
            key = rank // _ROW_CAP * (n + 1) + key
            order = key.argsort()
            key, tok, wgt, pick = key[order], tok[order], wgt[order], pick[order]
        counts = torch.zeros(tiles * (n + 1), dtype=torch.long, device=dev)
        counts = counts.scatter_add_(0, key, torch.ones_like(key)).view(tiles, n + 1)
        per_tile = counts.sum(1)
        starts = per_tile.cumsum(0) - per_tile
        pos = torch.arange(rows, device=dev)
        xh = x.contiguous().to(torch.float16)
        # Each sorted row owns a slot, summed per token in fixed k order (the kernel's
        # own scatter-add arrives in a random order, so it is not repeatable)
        slots = torch.empty(rows, hidden, dtype=torch.float32, device=dev)
        out = torch.zeros(tokens, hidden, dtype=torch.float32, device=dev)
        temps = _get_temps(dev, layer.exl3_hidden, layer.exl3_inter)
        kg, ku, kd = layer.exl3_ks
        for t in range(tiles):
            tok_t, wgt_t = tok, wgt
            if tiles > 1:
                idx = (starts[t] + pos).clamp(max=rows - 1)
                tok_t, wgt_t = tok[idx], wgt[idx]
            base = starts[t] + counts[t].cumsum(0) - counts[t]
            for lo, hi, m_tile in _ROW_TIERS:
                ext.exl3_moe(
                    xh, out, counts[t], tok_t, wgt_t, *temps,
                    _ACT_SILU, kg, ku, kd, *layer.exl3_ptrs,
                    False, True, False, True, False, True,
                    0.0, 0.0, -1, slots, base, lo, hi, m_tile, None,
                )  # fmt: skip
        slot = torch.empty_like(pick).scatter_(0, pick, pos)
        # Expert tables that make the kernel read slot `slot[i]` for local row i
        zero, weighted = torch.zeros_like(counts[0, :n]), torch.ones_like(counts[0, :n])
        ext.exl3_moe_gather(out, slots, local, slot, zero, zero, weighted, wgt)
        return out.to(x.dtype)

    @staticmethod
    def _apply_coop(layer, x, topk_weights, topk_ids) -> torch.Tensor:
        """Decode batch: gate/up, activation and down in two fused launches."""
        import exllamav3_ext as ext

        tokens = x.shape[0]
        kg, ku, kd = layer.exl3_ks
        scratch = _get_coop_scratch(
            x.device, layer.exl3_hidden, layer.exl3_dims, topk_ids.shape[-1]
        )
        # bf16 IO: the kernel reads bf16 x, int32 ids, fp32 weights and writes bf16
        bf16 = layer.exl3_bf16_io and x.dtype == torch.bfloat16
        out = x.new_empty(x.shape) if bf16 else scratch[-1][:tokens]
        ext.exl3_moe_coop(
            x.contiguous() if bf16 else x.contiguous().to(torch.float16),
            topk_ids.contiguous() if bf16 else topk_ids.long().contiguous(),
            topk_weights.float().contiguous() if bf16
            else topk_weights.to(torch.float16).contiguous(),
            *layer.exl3_range, layer.exl3_dims[0], *layer.exl3_ptrs,
            None, None, None, kg, ku, kd, False, True,
            _ACT_SILU, 0.0, 0.0, True, *scratch[:-1], out, None, None,
        )  # fmt: skip
        return out if bf16 else out.to(x.dtype, copy=True)
