# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80/SM89 Triton FP8 MQA logits fallback for DSA indexer (prefill + paged decode).

DeepGEMM's `fp8_fp4_(paged_)mqa_logits` requires SM90+. On SM80/SM89, every
finite E4M3FN value (4-bit exp, 3-bit mantissa) embeds losslessly in BF16
(8-bit exp, 7-bit mantissa), so dequantizing E4M3FN -> BF16 and running
`tl.dot(..., out_dtype=tl.float32)` executes on Ampere/Ada BF16 Tensor Cores
with exact FP32 accumulation and full CUDA Graph compatibility.
"""

from __future__ import annotations

import torch

from vllm.models.mistral.mistral5.nvidia.fp8_e4m3fn_emul import e4m3fn_u8_to_f32
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.native_e4m3 import has_native_e4m3


@triton.jit(
    do_not_specialize=["w_stride_m", "out_stride_m"],
    do_not_specialize_on_alignment=[
        "k_ptr",
        "k_scale_ptr",
        "w_ptr",
        "ks_ptr",
        "ke_ptr",
    ],
)
def _sm80_fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    w_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    q_stride_m,
    q_stride_h,
    k_stride_n,
    w_stride_m,
    out_stride_m,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EMULATE_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)

    ks = tl.load(ks_ptr + row)
    ke = tl.load(ke_ptr + row)
    seq_len = ke - ks

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < seq_len
    if pid_n * BLOCK_N >= seq_len:
        out_mask = n_offs < out_stride_m
        tl.store(
            out_ptr + row * out_stride_m + n_offs,
            tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32),
            mask=out_mask,
        )
        return

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    d_offs = tl.arange(0, HEAD_DIM)

    q_ptrs = q_ptr + row * q_stride_m + h_offs[:, None] * q_stride_h + d_offs[None, :]
    q_raw = tl.load(q_ptrs, mask=h_mask[:, None], other=0)
    if EMULATE_FP8:
        q_bf16 = e4m3fn_u8_to_f32(q_raw).to(tl.bfloat16)
    else:
        q_bf16 = q_raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    w = tl.load(w_ptr + row * w_stride_m + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    k_idx = ks + n_offs
    k_ptrs = k_ptr + k_idx[:, None].to(tl.int64) * k_stride_n + d_offs[None, :]
    k_raw = tl.load(k_ptrs, mask=n_mask[:, None], other=0)
    if EMULATE_FP8:
        k_bf16 = e4m3fn_u8_to_f32(k_raw).to(tl.bfloat16)
    else:
        k_bf16 = k_raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    k_scale = tl.load(k_scale_ptr + k_idx, mask=n_mask, other=0.0).to(tl.float32)

    dots = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
    scores = tl.maximum(dots, 0.0)
    logits = tl.sum(scores * w[:, None], axis=0) * k_scale
    logits = tl.where(n_mask, logits, -float("inf"))

    out_mask = n_offs < out_stride_m
    tl.store(out_ptr + row * out_stride_m + n_offs, logits, mask=out_mask)


@triton.jit(
    do_not_specialize=["w_stride_m", "bt_stride_b", "out_stride_m", "next_n"],
    do_not_specialize_on_alignment=[
        "w_ptr",
        "ctx_lens_ptr",
        "block_tables_ptr",
        "indices_ptr",
    ],
)
def _sm80_fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_u8_ptr,
    kv_f32_ptr,
    w_ptr,
    ctx_lens_ptr,
    block_tables_ptr,
    indices_ptr,
    out_ptr,
    q_stride_m,
    q_stride_h,
    w_stride_m,
    bt_stride_b,
    out_stride_m,
    block_size,
    block_stride_bytes,
    next_n,
    ctx_len_per_row: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EMULATE_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)

    if HAS_INDICES:  # noqa: SIM108
        req_id = tl.load(indices_ptr + row)
    else:
        req_id = row // next_n

    ctx_idx = row if ctx_len_per_row else req_id
    ctx_len = tl.load(ctx_lens_ptr + ctx_idx)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_mask = n_offs < out_stride_m
    if pid_n * BLOCK_N >= ctx_len:
        tl.store(
            out_ptr + row * out_stride_m + n_offs,
            tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32),
            mask=out_mask,
        )
        return

    n_mask = n_offs < ctx_len
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    d_offs = tl.arange(0, HEAD_DIM)

    q_ptrs = q_ptr + row * q_stride_m + h_offs[:, None] * q_stride_h + d_offs[None, :]
    q_raw = tl.load(q_ptrs, mask=h_mask[:, None], other=0)
    if EMULATE_FP8:
        q_bf16 = e4m3fn_u8_to_f32(q_raw).to(tl.bfloat16)
    else:
        q_bf16 = q_raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    w = tl.load(w_ptr + row * w_stride_m + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    logical_blk = n_offs // block_size
    blk_off = n_offs % block_size
    phys_blk = tl.load(
        block_tables_ptr + req_id.to(tl.int64) * bt_stride_b + logical_blk,
        mask=n_mask,
        other=0,
    ).to(tl.int64)
    blk_start = phys_blk * block_stride_bytes

    k_byte_ptrs = (
        kv_u8_ptr
        + blk_start[:, None]
        + blk_off[:, None].to(tl.int64) * HEAD_DIM
        + d_offs[None, :]
    )
    k_raw = tl.load(k_byte_ptrs, mask=n_mask[:, None], other=0)
    if EMULATE_FP8:
        k_bf16 = e4m3fn_u8_to_f32(k_raw).to(tl.bfloat16)
    else:
        k_bf16 = k_raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    scale_f32_offs = (blk_start + block_size.to(tl.int64) * HEAD_DIM) // 4 + blk_off.to(
        tl.int64
    )
    k_scale = tl.load(kv_f32_ptr + scale_f32_offs, mask=n_mask, other=0.0).to(
        tl.float32
    )

    dots = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
    scores = tl.maximum(dots, 0.0)
    logits = tl.sum(scores * w[:, None], axis=0) * k_scale
    logits = tl.where(n_mask, logits, -float("inf"))

    tl.store(out_ptr + row * out_stride_m + n_offs, logits, mask=out_mask)


def sm80_fp8_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    q_fp8, q_scale = q
    k_fp8, k_scales = kv
    if q_scale is not None:
        raise NotImplementedError(
            "SM80/SM89 fallback currently supports FP8 Q (q_scale=None)"
        )
    M, H, D = q_fp8.shape
    out = torch.empty((M, max_seqlen_k), dtype=torch.float32, device=q_fp8.device)
    if M == 0 or max_seqlen_k == 0:
        return out.to(logits_dtype) if logits_dtype != torch.float32 else out

    emulate_fp8 = not has_native_e4m3()
    q_in = q_fp8.view(torch.uint8)
    k_in = k_fp8.view(torch.uint8)
    k_sc = k_scales.contiguous()
    w = weights.contiguous()

    block_h = max(16, triton.next_power_of_2(H))
    block_n = 64
    grid = (M, triton.cdiv(max_seqlen_k, block_n))
    _sm80_fp8_mqa_logits_kernel[grid](
        q_in,
        k_in,
        k_sc,
        w,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        q_in.stride(0),
        q_in.stride(1),
        k_in.stride(0),
        w.stride(0),
        out.stride(0),
        H=H,
        BLOCK_H=block_h,
        HEAD_DIM=D,
        BLOCK_N=block_n,
        EMULATE_FP8=emulate_fp8,
        num_warps=4,
        num_stages=2,
    )
    return out.to(logits_dtype) if logits_dtype != torch.float32 else out


def sm80_fp8_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    logits_dtype: torch.dtype = torch.float32,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    del schedule_metadata
    q_fp8, q_scale = q
    if q_scale is not None:
        raise NotImplementedError(
            "SM80/SM89 fallback currently supports FP8 Q (q_scale=None)"
        )
    if q_fp8.ndim == 4:
        B, next_n, H, D = q_fp8.shape
        q_3d = q_fp8.reshape(B * next_n, H, D)
    else:
        M, H, D = q_fp8.shape
        next_n = 1
        q_3d = q_fp8
    M = q_3d.shape[0]
    out = torch.empty((M, max_model_len), dtype=torch.float32, device=q_3d.device)
    if M == 0 or max_model_len == 0:
        return out.to(logits_dtype) if logits_dtype != torch.float32 else out

    emulate_fp8 = not has_native_e4m3()
    q_in = q_3d.view(torch.uint8)
    kv_u8 = kv_cache.view(torch.uint8)
    kv_f32 = kv_u8.view(torch.float32)
    block_size = kv_cache.shape[1]
    block_stride_bytes = kv_u8.stride(0)
    w = weights.reshape(M, H).contiguous()
    ctx_flat = context_lens.reshape(-1).contiguous()
    ctx_len_per_row = ctx_flat.numel() == M
    has_indices = indices is not None
    idx_arg = indices if indices is not None else ctx_flat

    block_h = max(16, triton.next_power_of_2(H))
    block_n = 64
    grid = (M, triton.cdiv(max_model_len, block_n))
    _sm80_fp8_paged_mqa_logits_kernel[grid](
        q_in,
        kv_u8,
        kv_f32,
        w,
        ctx_flat,
        block_tables,
        idx_arg,
        out,
        q_in.stride(0),
        q_in.stride(1),
        w.stride(0),
        block_tables.stride(0),
        out.stride(0),
        block_size,
        block_stride_bytes,
        next_n,
        ctx_len_per_row=ctx_len_per_row,
        HAS_INDICES=has_indices,
        H=H,
        BLOCK_H=block_h,
        HEAD_DIM=D,
        BLOCK_N=block_n,
        EMULATE_FP8=emulate_fp8,
        num_warps=4,
        num_stages=2,
    )
    return out.to(logits_dtype) if logits_dtype != torch.float32 else out
