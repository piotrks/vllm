# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 on SM8x: class and kernel choice, and E4M3FN without native FP8.

The GPU tests come from https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/16
by Sifr-Dev."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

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
    sm80_mqa_logits,
    sparse_mqa_fp8_cache,
    sparse_mqa_triton,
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
from vllm.v1.attention.ops import common, native_e4m3

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
needs_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="needs a GPU with native FP8",
)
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


class _RecordedKernel:
    """Stands in for a Triton kernel and keeps the constants of its last call."""

    def __init__(self) -> None:
        self.constants: dict[str, Any] = {}

    def __getitem__(self, grid: tuple[int, ...]) -> _RecordedKernel:
        return self

    def __call__(self, *args: Any, **constants: Any) -> None:
        self.constants = constants


def _int32(*shape: int) -> torch.Tensor:
    return torch.ones(shape, dtype=torch.int32)


def _query_fp8(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float8_e4m3fn)


def _bf16(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.bfloat16)


def _bytes(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.uint8)


def _attend(num_splits: int) -> None:
    triton_sparse_mqa_fp8_fwd(
        _bf16(1, 8, 256),
        _bytes(64, 1, 528),
        _int32(1, 1, 512),
        1.0,
        num_splits=num_splits,
    )


FP8_KERNEL_CALLS: list[tuple[Any, str, str, Callable[[], Any]]] = [
    (
        indexer,
        "_fused_indexer_q_quant_scale_kernel",
        "EMULATE_FP8",
        lambda: indexer._mistral5_indexer_q_quant_scale(
            _bf16(2, 4, 128), _bf16(2, 4), 4, 1.0, 0.0
        ),
    ),
    (
        indexer,
        "_fused_indexer_k_norm_cache_kernel",
        "EMULATE_FP8",
        lambda: indexer._mistral5_indexer_k_norm_cache_write(
            _bf16(2, 128), _bf16(128), _bf16(128), 1e-6, _bytes(1, 64, 132), "k"
        ),
    ),
    (
        sparse_mqa_fp8_cache,
        "_write_fp8_rows_kernel",
        "EMULATE_FP8",
        lambda: sparse_mqa_fp8_cache.write_fp8_rows(
            _bf16(2, 256), _bf16(2, 256), _bytes(1, 64, 528), _int32(2)
        ),
    ),
    (
        sparse_mqa_triton,
        "_sparse_mqa_fp8_final_kernel",
        "EMULATE_FP8",
        lambda: _attend(num_splits=1),
    ),
    (
        sparse_mqa_triton,
        "_sparse_mqa_fp8_split_kernel",
        "EMULATE_FP8",
        lambda: _attend(num_splits=2),
    ),
    (
        sparse_mqa_triton,
        "_gather_mqa_fp8_rows_kernel",
        "EMULATE_FP8",
        lambda: triton_sparse_mqa_fp8_gather_bf16(_bytes(8, 1, 528), _int32(2)),
    ),
    (
        sm80_mqa_logits,
        "_sm80_fp8_mqa_logits_kernel",
        "EMULATE_FP8",
        lambda: sm80_mqa_logits.sm80_fp8_mqa_logits(
            (_query_fp8(1, 4, 128), None),
            (_query_fp8(8, 128), torch.ones(8)),
            torch.ones(1, 4),
            _int32(1),
            _int32(1),
            8,
        ),
    ),
    (
        sm80_mqa_logits,
        "_sm80_fp8_paged_mqa_logits_kernel",
        "EMULATE_FP8",
        lambda: sm80_mqa_logits.sm80_fp8_paged_mqa_logits(
            (_query_fp8(1, 1, 4, 128), None),
            _bytes(4, 64, 1, 132),
            torch.ones(1, 4),
            _int32(1, 1),
            _int32(1, 2),
            _int32(2, 2),
            128,
        ),
    ),
    (
        common,
        "_PACK_SEQ_TRITON_KERNEL",
        "pad_is_uint8",
        lambda: common.pack_seq_triton(_query_fp8(2, 128), _int32(2)),
    ),
]


@pytest.mark.parametrize(
    "capabilities,device,emulates",
    [
        ([(8, 9), (8, 6)], 0, False),
        ([(8, 9), (8, 6)], 1, True),
        ([(8, 6), (8, 9)], 0, True),
        ([(8, 6), (8, 9)], 1, False),
        ([(8, 6), (8, 6)], 1, True),
    ],
)
@pytest.mark.parametrize(
    "module,kernel,flag,call", FP8_KERNEL_CALLS, ids=[c[1] for c in FP8_KERNEL_CALLS]
)
def test_fp8_path_follows_the_current_card(
    monkeypatch: pytest.MonkeyPatch,
    capabilities: list[tuple[int, int]],
    device: int,
    emulates: bool,
    module: Any,
    kernel: str,
    flag: str,
    call: Callable[[], Any],
) -> None:
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        lambda device_id=0: DeviceCapability(*capabilities[device_id]),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda index=None: capabilities[device if index is None else index],
    )
    monkeypatch.setattr(
        indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"k": SimpleNamespace(slot_mapping=_int32(2))}
        ),
    )
    monkeypatch.setattr(indexer, "_resolve_layer_name", lambda name: name)
    recorded = _RecordedKernel()
    monkeypatch.setattr(module, kernel, recorded)
    monkeypatch.setattr(
        sparse_mqa_triton, "_sparse_mqa_merge_kernel", _RecordedKernel()
    )
    call()
    assert recorded.constants[flag] is emulates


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


@needs_sm89
def test_native_and_software_fp8_give_equal_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cards of a pair read the same KV bytes, so both paths must agree."""
    torch.manual_seed(11)
    tokens, block, heads, top_k = 600, 64, 24, 512
    key, value = torch.randn((2, tokens, 256), dtype=torch.bfloat16, device="cuda")
    key[0].zero_()
    value[1] *= 1e-4
    slots = torch.randperm(tokens, device="cuda")
    index_key = torch.randn((tokens, 128), dtype=torch.bfloat16, device="cuda")
    weight = torch.ones(128, dtype=torch.bfloat16, device="cuda")
    query = torch.randn((2, heads, 256), dtype=torch.bfloat16, device="cuda")
    index_query = torch.randn((2, heads, 128), dtype=torch.bfloat16, device="cuda")
    head_weights = torch.rand((2, heads), dtype=torch.bfloat16, device="cuda")
    rows = slots[:top_k].int()
    indices = rows.expand(2, 1, top_k).contiguous()
    starts = torch.zeros(2, dtype=torch.int32, device="cuda")
    ends = torch.tensor([tokens // 2, tokens], dtype=torch.int32, device="cuda")
    table = torch.arange(10, dtype=torch.int32, device="cuda").view(1, 10)
    monkeypatch.setattr(
        indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"k": SimpleNamespace(slot_mapping=slots)}
        ),
    )
    monkeypatch.setattr(indexer, "_resolve_layer_name", lambda name: name)

    def run_every_kernel() -> dict[str, torch.Tensor]:
        cache = torch.zeros((10, block, 528), dtype=torch.uint8, device="cuda")
        sparse_mqa_fp8_cache.write_fp8_rows(key, value, cache, slots)
        flat = cache.view(-1, 1, 528)
        index_cache = torch.zeros((10, block, 132), dtype=torch.uint8, device="cuda")
        indexer._mistral5_indexer_k_norm_cache_write(
            index_key, weight, torch.zeros_like(weight), 1e-6, index_cache, "k"
        )
        query_fp8, scaled = indexer._mistral5_indexer_q_quant_scale(
            index_query, head_weights, heads, 0.5, 0.0
        )
        prefill_key = query_fp8.view(-1, 128)
        key_count = len(prefill_key)
        return {
            "cache": cache,
            "index_cache": index_cache,
            "index_query": query_fp8.view(torch.uint8),
            "index_weights": scaled,
            "gathered": triton_sparse_mqa_fp8_gather_bf16(flat, rows),
            "attention": triton_sparse_mqa_fp8_fwd(
                query, flat, indices, 1 / 16, num_splits=1
            )[0],
            "split_attention": triton_sparse_mqa_fp8_fwd(
                query, flat, indices, 1 / 16, num_splits=2
            )[0],
            "prefill_scores": sm80_mqa_logits.sm80_fp8_mqa_logits(
                (query_fp8, None),
                (prefill_key, torch.ones(key_count, device="cuda")),
                scaled,
                starts,
                ends.clamp(max=key_count),
                key_count,
            ),
            "paged_scores": sm80_mqa_logits.sm80_fp8_paged_mqa_logits(
                (query_fp8.unsqueeze(0), None),
                index_cache.unsqueeze(2),
                scaled,
                ends.view(1, 2),
                table,
                torch.zeros((2, 2), dtype=torch.int32, device="cuda"),
                tokens,
            ),
            "packed": common.pack_seq_triton(
                query_fp8, torch.ones(2, dtype=torch.int32, device="cuda"), 0
            ).view(torch.uint8),
        }

    assert native_e4m3.has_native_e4m3()
    native = run_every_kernel()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 6))
    assert not native_e4m3.has_native_e4m3()
    software = run_every_kernel()
    # Scores are float32 sums, and the compiler may add them in another order.
    scores = {name: native.pop(name) for name in ("prefill_scores", "paged_scores")}
    torch.testing.assert_close(
        scores, {name: software.pop(name) for name in scores}, rtol=1e-5, atol=1e-5
    )
    different = [k for k in native if not torch.equal(native[k], software[k])]
    assert not different
