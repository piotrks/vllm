# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise OCP E4M3FN conversion helpers for GPUs without native FP8 (SM80)."""

from __future__ import annotations

from vllm.triton_utils import tl, triton


@triton.jit
def e4m3fn_u8_to_f32(b: tl.tensor) -> tl.tensor:
    """Decode uint8 OCP E4M3FN bit patterns to IEEE-754 float32."""
    u = b.to(tl.uint32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    man = u & 0x07

    norm_bits = sign | ((exp + 120) << 23) | (man << 20)
    # Scale subnormal integer mantissa (1..7) by 2^-9, then apply sign bit.
    sub_mag_bits = (man.to(tl.float32) * 0.001953125).to(tl.uint32, bitcast=True)
    exp0_bits = tl.where(man == 0, sign, sign | sub_mag_bits)
    f32_bits = tl.where(
        (u & 0x7F) == 0x7F,
        sign | 0x7FF00000,
        tl.where(exp == 0, exp0_bits, norm_bits),
    )
    return f32_bits.to(tl.float32, bitcast=True)


@triton.jit
def f32_to_e4m3fn_u8(x: tl.tensor) -> tl.tensor:
    """Encode float32 values to uint8 OCP E4M3FN (round-to-nearest-even, satfinite)."""
    xbits = x.to(tl.uint32, bitcast=True)
    sign = (xbits >> 24) & 0x80
    abs_bits = xbits & 0x7FFFFFFF

    # Normal E4M3FN regime (|x| >= 2^-6): bias shift 127 -> 7, 3-bit mantissa.
    # Mask shifts to avoid negative shifts inside unexecuted tl.where branches.
    round_add = tl.full(abs_bits.shape, 0x7FFFF, dtype=tl.uint32) + (
        (abs_bits >> 20) & 1
    )
    rounded_norm = abs_bits + round_add
    norm_payload = tl.minimum((rounded_norm - (120 << 23)) >> 20, 0x7E)

    # Subnormal E4M3FN regime (2^-10 <= |x| < 2^-6): step quantum 2^-9.
    f32_exp = ((abs_bits >> 23) & 0xFF).to(tl.int32)
    rshift = tl.maximum(tl.minimum(141 - f32_exp, 29), 21).to(tl.uint32)
    mant_full = 0x00800000 | (abs_bits & 0x007FFFFF)
    one = tl.full(abs_bits.shape, 1, dtype=tl.uint32)
    half = one << (rshift - 1)
    low = mant_full & ((one << rshift) - 1)
    lsb = (mant_full >> rshift) & 1
    round_up = (low > half) | ((low == half) & (lsb != 0))
    sub_payload = (mant_full >> rshift) + round_up.to(tl.uint32)
    sub_payload = tl.where(abs_bits < 0x3A000000, 0, sub_payload)

    finite_payload = tl.where(
        abs_bits >= 0x43E00000,
        0x7E,
        tl.where(abs_bits >= 0x3C800000, norm_payload, sub_payload),
    )
    payload = tl.where(abs_bits > 0x7F800000, 0x7F, finite_payload)
    return (sign | payload).to(tl.uint8)
