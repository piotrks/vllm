# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the exl3 quantization method (fake tensors, fake kernel)."""

import sys
import types

import pytest
import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.exl3 import (
    Exl3Config,
    Exl3LinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)

# Checkpoint-style names (Qwen3.8-Flash-Next-4.05bpw headers).
CKPT = "model.language_model."
L0 = CKPT + "layers.0."
TRELLIS_MODULES = {
    L0 + "self_attn.q_proj",
    L0 + "self_attn.k_proj",
    L0 + "self_attn.v_proj",
    L0 + "self_attn.o_proj",
    L0 + "self_attn.indexer.index_qk_proj",
    L0 + "mlp.shared_expert.gate_proj",
    L0 + "mlp.shared_expert.up_proj",
    L0 + "mlp.shared_expert.down_proj",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.v_proj",
    "mtp.fc_hidden",
    "lm_head",
}
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
QCFG = {"quant_method": "exl3", "bits": 4.05, "head_bits": 6, "codebook": "mul1"}


def make_config():
    assert isinstance(Exl3Config.from_config(QCFG), Exl3Config)
    cfg = Exl3Config(TRELLIS_MODULES)
    cfg.packed_modules_mapping = PACKED
    return cfg


def fake(cls):
    return object.__new__(cls)


def test_config_parses_and_routes_by_trellis():
    assert get_quantization_config("exl3") is Exl3Config
    cfg = make_config()
    quantized = [
        (QKVParallelLinear, "model.layers.0.self_attn.qkv_proj"),
        (RowParallelLinear, "model.layers.0.self_attn.o_proj"),
        (ReplicatedLinear, "model.layers.0.self_attn.indexer.index_qk_proj"),
        (MergedColumnParallelLinear, "model.layers.0.mlp.shared_expert.gate_up_proj"),
        (QKVParallelLinear, "mtp.layers.0.self_attn.qkv_proj"),
        (ColumnParallelLinear, "mtp.fc_hidden"),
        (ParallelLMHead, "lm_head"),
    ]
    for cls, prefix in quantized:
        method = cfg.get_quant_method(fake(cls), prefix)
        assert isinstance(method, Exl3LinearMethod), prefix


def test_layer_without_trellis_stays_unquantized():
    cfg = make_config()
    plain = [
        (ReplicatedLinear, "model.layers.0.mlp.gate"),
        (ReplicatedLinear, "model.layers.0.mlp.shared_expert_gate"),
        (ReplicatedLinear, "model.layers.0.mlp_hyper_connection.hc_proj"),
        (ReplicatedLinear, "mtp.layers.0.mlp.gate"),
        (MergedColumnParallelLinear, "model.layers.0.linear_attn.in_proj_ba"),
        (LinearBase, "visual.blocks.0.attn.qkv"),
    ]
    for cls, prefix in plain:
        method = cfg.get_quant_method(fake(cls), prefix)
        assert isinstance(method, UnquantizedLinearMethod), prefix
    embed = cfg.get_quant_method(fake(ParallelLMHead), "model.embed_tokens")
    assert isinstance(embed, UnquantizedEmbeddingMethod)


def test_routed_experts_not_supported():
    with pytest.raises(NotImplementedError):
        make_config().get_quant_method(
            fake(RoutedExperts), "model.layers.0.mlp.experts"
        )


def _new_layer(method, in_f, out_sizes, **kw):
    layer = torch.nn.Module()
    method.create_weights(
        layer, in_f, out_sizes, in_f, sum(out_sizes), torch.float16, **kw
    )
    return layer


def _shard_tensors(in_f, out_f, k, tag):
    return {
        "trellis": torch.zeros(in_f // 16, out_f // 16, 16 * k, dtype=torch.int16),
        "suh": torch.full((in_f,), float(tag), dtype=torch.float16),
        "svh": torch.full((out_f,), float(tag), dtype=torch.float16),
        "mul1": torch.tensor(1, dtype=torch.int32),
    }


def _load(layer, shard_id, tensors):
    for name, w in tensors.items():
        p = getattr(layer, name)
        p.weight_loader(p, w, shard_id)


def test_merged_parts_follow_shard_order_with_own_scales():
    method = Exl3LinearMethod(make_config())
    layer = _new_layer(method, 32, [128, 128, 256])
    for sid, out_f, tag in [("v", 256, 3), ("q", 128, 1), ("k", 128, 2)]:
        _load(layer, sid, _shard_tensors(32, out_f, 5, tag))
    method.process_weights_after_loading(layer)
    assert [p.svh.numel() for p in layer.exl3_parts] == [128, 128, 256]
    assert [int(p.suh[0]) for p in layer.exl3_parts] == [1, 2, 3]
    assert all(
        p.K == 5 and p.trellis.shape == (2, p.svh.numel() // 16, 80)
        for p in layer.exl3_parts
    )
    assert not hasattr(layer, "trellis")


def test_tensor_parallel_not_supported():
    method = Exl3LinearMethod(make_config())
    with pytest.raises(NotImplementedError):
        method.create_weights(torch.nn.Module(), 16, [64], 32, 64, torch.float16)


def test_apply_runs_each_part_and_concatenates(monkeypatch):
    calls = []

    def exl3_gemm(x, trellis, y, suh, xh, svh, shape, mcg, mul1, sms):
        calls.append((mcg, mul1))
        y.fill_(float(suh[0]))
        return 0

    monkeypatch.setitem(
        sys.modules, "exllamav3_ext", types.SimpleNamespace(exl3_gemm=exl3_gemm)
    )
    method = Exl3LinearMethod(make_config())
    layer = _new_layer(method, 32, [128, 128])
    for sid, tag in [(1, 2), (0, 1)]:
        _load(layer, sid, _shard_tensors(32, 128, 4, tag))
    method.process_weights_after_loading(layer)
    out = method.apply(layer, torch.ones(3, 32, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and out.shape == (3, 256)
    assert out[:, :128].eq(1).all() and out[:, 128:].eq(2).all()
    assert calls == [(False, True), (False, True)]
