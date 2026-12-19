# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM8x index scorer against a plain FP32 reference, on the CPU (the kernel body
run by numpy) and on the GPU.

From https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/16 by Sifr-Dev."""

from __future__ import annotations

import pytest
import torch

from tests.models.mistral.triton_numpy import NumpyKernel, make_tl
from vllm.models.mistral.mistral5.nvidia import fp8_e4m3fn_emul
from vllm.models.mistral.mistral5.nvidia import sm80_mqa_logits as mqa
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

ON_GPU = torch.cuda.is_available()
DEVICE = "cuda" if ON_GPU else "cpu"


@pytest.fixture(autouse=True)
def numpy_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a GPU, run the kernels of an SM86 card through numpy."""
    if ON_GPU:
        return
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        lambda *args, **kwargs: DeviceCapability(8, 6),
    )
    monkeypatch.setattr(fp8_e4m3fn_emul, "tl", make_tl())
    monkeypatch.setattr(mqa, "e4m3fn_u8_to_f32", fp8_e4m3fn_emul.e4m3fn_u8_to_f32.fn)
    for name in ("_sm80_fp8_mqa_logits_kernel", "_sm80_fp8_paged_mqa_logits_kernel"):
        monkeypatch.setattr(mqa, name, NumpyKernel(monkeypatch, mqa, name))


def _reference(q, k, k_scale, w):
    scores = torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
    return (scores * w[:, :, None]).sum(dim=1) * k_scale[None, :]


def _inputs(m=17, n=130, h=32, d=128):
    torch.manual_seed(42)
    q = (torch.randn(m, h, d, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    k = (torch.randn(n, d, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    k_scale = torch.rand(n, device=DEVICE) + 0.1
    w = torch.randn(m, h, device=DEVICE)
    return q, k, k_scale, w


def test_prefill_mqa_logits_matches_fp32_reference():
    q, k, k_scale, w = _inputs()
    m, n = q.shape[0], k.shape[0]
    ks = torch.zeros(m, dtype=torch.int32, device=DEVICE)
    ke = torch.tensor(
        [min(n, (i + 1) * 7) for i in range(m)], dtype=torch.int32, device=DEVICE
    )
    got = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, n)
    ref = _reference(q, k, k_scale, w)
    for i in range(m):
        length = int(ke[i])
        torch.testing.assert_close(
            got[i, :length], ref[i, :length], atol=1e-4, rtol=1e-4
        )
        assert torch.isneginf(got[i, length:]).all()


def test_prefill_mqa_logits_honors_row_start_offsets():
    q, k, k_scale, w = _inputs(m=5, n=96)
    ks = torch.tensor([0, 3, 10, 40, 64], dtype=torch.int32, device=DEVICE)
    ke = torch.tensor([20, 50, 70, 96, 96], dtype=torch.int32, device=DEVICE)
    max_len = int((ke - ks).max())
    got = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, max_len)
    ref = _reference(q, k, k_scale, w)
    for i in range(q.shape[0]):
        s, e = int(ks[i]), int(ke[i])
        torch.testing.assert_close(got[i, : e - s], ref[i, s:e], atol=1e-4, rtol=1e-4)


def test_paged_decode_mqa_logits_matches_reference():
    q, k, k_scale, w = _inputs()
    h, d = q.shape[1], q.shape[2]
    b, next_n, block_size, num_blocks = 3, 2, 64, 16
    kv = torch.zeros((num_blocks, block_size, d + 4), dtype=torch.uint8, device=DEVICE)
    block_tables = torch.tensor(
        [[2, 5, 0], [1, 7, 3], [4, 6, 8]], dtype=torch.int32, device=DEVICE
    )
    ctx = torch.tensor(
        [[40, 41], [129, 130], [70, 71]], dtype=torch.int32, device=DEVICE
    )
    for r in range(b):
        for j in range(130):
            blk, off = int(block_tables[r, j // block_size]), j % block_size
            flat = kv[blk].reshape(-1)
            flat[off * d : (off + 1) * d] = k[j].view(torch.uint8)
            flat.view(torch.float32)[block_size * d // 4 + off] = k_scale[j]
    q4 = q[: b * next_n].reshape(b, next_n, h, d)
    got = mqa.sm80_fp8_paged_mqa_logits(
        (q4, None),
        kv.unsqueeze(2),
        w[: b * next_n],
        ctx,
        block_tables,
        torch.zeros((2, 2), dtype=torch.int32, device=DEVICE),
        140,
    )
    ref = _reference(q, k, k_scale, w)
    for r in range(b):
        for s in range(next_n):
            row, length = r * next_n + s, int(ctx[r, s])
            torch.testing.assert_close(
                got[row, :length], ref[row, :length], atol=1e-4, rtol=1e-4
            )
            assert torch.isneginf(got[row, length:]).all()


@pytest.mark.skipif(not ON_GPU, reason="needs a GPU")
def test_prefill_mqa_logits_cudagraph_replay_bit_exact():
    q, k, k_scale, w = _inputs(m=8, n=64)
    ks = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    ke = torch.full((8,), 64, dtype=torch.int32, device=DEVICE)
    eager = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mqa.sm80_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke, 64)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, eager)
