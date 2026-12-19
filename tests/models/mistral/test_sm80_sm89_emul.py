# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 on SM8x: class and kernel choice, and E4M3FN without native FP8.

The GPU tests come from https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/16
by Sifr-Dev."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.models.mistral.triton_numpy import make_tl, tile
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as oracle_mxfp4
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.nvidia import (
    fp8_e4m3fn_emul,
    indexer,
    sparse_mqa_fp8_cache,
)
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import MistralSparseMQABackend
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
)
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils import deep_gemm

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
on_sm8x = [DeviceCapability(8, 6), DeviceCapability(8, 9)]


def _set_capability(
    monkeypatch: pytest.MonkeyPatch, capability: DeviceCapability
) -> None:
    monkeypatch.setattr(
        type(current_platform), "get_device_capability", lambda *a, **k: capability
    )


@pytest.mark.parametrize("capability", on_sm8x)
@pytest.mark.parametrize("backend", ["humming", "marlin"])
def test_sm8x_runs_the_requested_expert_kernel(
    monkeypatch: pytest.MonkeyPatch, capability: DeviceCapability, backend: str
) -> None:
    _set_capability(monkeypatch, capability)
    config = make_dummy_moe_config(activation=MoEActivation.CLAMPED_RELU2_NO_MUL)
    config.moe_backend = backend
    chosen, experts = oracle_mxfp4.select_deepseek_v4_mxfp4_moe_backend(config)
    assert chosen.value == backend.upper()
    assert experts is not None
    assert Mistral5QuantConfig.get_min_capability() <= capability.to_int()
    assert MistralSparseMQABackend.supports_compute_capability(capability)


@pytest.mark.parametrize("capability", on_sm8x)
def test_humming_runs_no_mxfp8_activations_on_sm8x(
    monkeypatch: pytest.MonkeyPatch, capability: DeviceCapability
) -> None:
    _set_capability(monkeypatch, capability)
    assert oracle_mxfp4._humming_lacks_activation(kMxfp8Dynamic, False)
    _set_capability(monkeypatch, DeviceCapability(9, 0))
    assert not oracle_mxfp4._humming_lacks_activation(kMxfp8Dynamic, False)
    assert oracle_mxfp4._humming_lacks_activation(kMxfp8Dynamic, True)


def _encode_inputs() -> torch.Tensor:
    """All finite codes, their midpoints and next-door values, the subnormal and
    saturation edges, random values."""
    codes = torch.arange(0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    middles = (codes[:-1] + codes[1:]) / 2
    edges = torch.tensor([2.0**-15, 2.0**-10, 2.0**-10 + 2.0**-20, 449.0, 464.0, 1e6])
    torch.manual_seed(0)
    positive = torch.cat(
        [
            codes,
            middles,
            torch.nextafter(middles, torch.tensor(0.0)),
            torch.nextafter(middles, torch.tensor(1e9)),
            edges,
            torch.rand(4096) * 500.0,
            torch.rand(4096) * 0.02,
        ]
    )
    return torch.cat([positive, -positive])


def _encode_reference(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def test_software_fp8_matches_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fp8_e4m3fn_emul, "tl", make_tl())
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = fp8_e4m3fn_emul.e4m3fn_u8_to_f32.fn(tile(codes.numpy()))
    reference = codes.view(torch.float8_e4m3fn).float().numpy()
    number = ~np.isnan(reference)
    assert number.sum() == 254
    assert (decoded.view(np.uint32) == reference.view(np.uint32))[number].all()
    assert np.isnan(decoded[~number]).all()

    x = _encode_inputs()
    encoded = fp8_e4m3fn_emul.f32_to_e4m3fn_u8.fn(tile(x.numpy()))
    assert (np.asarray(encoded) == _encode_reference(x).numpy()).all()


@needs_cuda
def test_software_fp8_matches_torch_on_gpu() -> None:
    from vllm.triton_utils import tl, triton

    decode, encode = fp8_e4m3fn_emul.e4m3fn_u8_to_f32, fp8_e4m3fn_emul.f32_to_e4m3fn_u8

    @triton.jit
    def decode_kernel(codes, out):
        idx = tl.arange(0, 256)
        tl.store(out + idx, decode(tl.load(codes + idx)))

    @triton.jit
    def encode_kernel(x, out, n):
        idx = tl.program_id(0) * 256 + tl.arange(0, 256)
        mask = idx < n
        tl.store(out + idx, encode(tl.load(x + idx, mask=mask, other=0.0)), mask=mask)

    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    decoded = torch.empty(256, dtype=torch.float32, device="cuda")
    decode_kernel[(1,)](codes, decoded)
    reference = codes.cpu().view(torch.float8_e4m3fn).float()
    number = ~reference.isnan()
    assert torch.equal(
        decoded.cpu()[number].view(torch.int32), reference[number].view(torch.int32)
    )
    assert decoded.cpu()[~number].isnan().all()

    x = _encode_inputs()
    encoded = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
    encode_kernel[(triton.cdiv(x.numel(), 256),)](x.cuda(), encoded, x.numel())
    assert torch.equal(encoded.cpu(), _encode_reference(x))


def _decode_rows(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """K and V of contiguous 528-byte rows, read with plain torch."""
    cache = cache.cpu()
    values = cache[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = cache[:, 512:].contiguous().view(torch.float32)
    key_value = (values.view(-1, 4, 128) * scales[..., None]).view(-1, 512)
    return key_value[:, :256], key_value[:, 256:]


@needs_cuda
def test_fp8_cache_write_and_sparse_attention_match_a_float_reference() -> None:
    torch.manual_seed(2026)
    tokens, block, heads, top_k, queries = 600, 64, 24, 512, 5
    key, value = torch.randn((2, tokens, 256), dtype=torch.bfloat16, device="cuda")
    key[0].zero_()
    value[1] *= 1e-4
    slots = torch.randperm(tokens, device="cuda")
    slots[3] = -1
    cache = torch.full((10, block, 528), 0xA5, dtype=torch.uint8, device="cuda")
    sparse_mqa_fp8_cache.write_fp8_rows(key, value, cache, slots)

    rows = cache.view(-1, 528)
    written = slots >= 0
    untouched = torch.ones(len(rows), dtype=torch.bool)
    untouched[slots[written].cpu()] = False
    assert (rows.cpu()[untouched] == 0xA5).all()
    cached_key, cached_value = _decode_rows(rows[slots[written]])
    for cached, source in ((cached_key, key), (cached_value, value)):
        source = source[written].float().cpu()
        torch.testing.assert_close(cached, source, rtol=0.0625, atol=0.004)
    assert not cached_key[0].any()

    picked = slots[written][: top_k + 8]
    flat_kv = rows.unsqueeze(1)
    dequantized = triton_sparse_mqa_fp8_gather_bf16(flat_kv, picked.int())
    all_key, all_value = _decode_rows(rows[picked])
    expected = torch.cat([all_key, all_value], dim=-1).bfloat16()
    assert torch.equal(dequantized[:, 0].cpu(), expected)

    query = torch.randn((queries, heads, 256), dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([1, 7, 128, 500, top_k], dtype=torch.int32, device="cuda")
    indices = torch.full((queries, 1, top_k), -1, dtype=torch.int32, device="cuda")
    for row, count in enumerate(counts.tolist()):
        indices[row, 0, :count] = picked[row : row + count].int()
    out = triton_sparse_mqa_fp8_fwd(query, flat_kv, indices, 1 / 16, None, counts)[0]
    for row, count in enumerate(counts.tolist()):
        row_key, row_value = all_key[row : row + count], all_value[row : row + count]
        scores = query[row].float().cpu() @ row_key.T / 16
        expected = scores.softmax(dim=-1) @ row_value
        torch.testing.assert_close(
            out[row].float().cpu(), expected, rtol=0.02, atol=0.01
        )


@needs_cuda
def test_indexer_scores_match_a_float_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Query quantization, key cache write and paged scoring, as the model runs them."""
    torch.manual_seed(7)
    tokens, block, heads, dim = 100, 64, 4, 128
    key = torch.randn((tokens, dim), dtype=torch.bfloat16, device="cuda")
    table = torch.tensor([[2, 0]], dtype=torch.int32, device="cuda")
    position = torch.arange(tokens, device="cuda")
    slots = table[0, position // block].long() * block + position % block
    monkeypatch.setattr(
        indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"k": SimpleNamespace(slot_mapping=slots)}
        ),
    )
    monkeypatch.setattr(indexer, "_resolve_layer_name", lambda name: name)
    weight = torch.ones(dim, dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((3, block, dim + 4), dtype=torch.uint8, device="cuda")
    indexer._mistral5_indexer_k_norm_cache_write(
        key, weight, torch.zeros_like(weight), 1e-6, cache, "k"
    )

    query = torch.randn((1, heads, dim), dtype=torch.bfloat16, device="cuda")
    head_weights = torch.rand((1, heads), dtype=torch.bfloat16, device="cuda")
    topk = torch.zeros((1, 2048), dtype=torch.int32, device="cuda")
    query_fp8, scaled_weights = indexer._mistral5_indexer_q_quant_scale(
        query, head_weights, heads, 0.5, 0.0, topk
    )
    assert (topk == -1).all()
    lengths = torch.tensor([[tokens]], dtype=torch.int32, device="cuda")
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(
        (query_fp8.unsqueeze(1), None),
        cache.unsqueeze(2),
        scaled_weights,
        lengths,
        table,
        deep_gemm.get_paged_mqa_logits_metadata(lengths, block, 1),
        128,
    )
    normed = torch.nn.functional.layer_norm(key.float(), (dim,), eps=1e-6)
    per_head = (query[0].float() @ normed.T).relu()
    expected = (per_head * head_weights[0, :, None].float()).sum(dim=0) * 0.5
    torch.testing.assert_close(scores[0, :tokens], expected, rtol=0.05, atol=0.5)
    assert scores[0, tokens:].isneginf().all()
