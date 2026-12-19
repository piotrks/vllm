# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the EXL3 PLE n-gram table (fake ext, tiny checkpoint)."""

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm.model_executor.layers.quantization.exl3 import Exl3Config
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLEDiskOffloadEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEExl3EmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
)

from .test_ple import _make_ple_from_checkpoint

HEADS, HEAD_DIM, WORDS = 2, 160, 61  # K=6: 1 + 160 * 6 / 16
PREFIX = "ngram_embedding"  # names relative to the PLE embedding module


def _computed_buffers() -> dict[str, torch.Tensor]:
    """The buffers the test module computes (ngram_size 2, 2 heads, base 8)."""
    sizes, offsets, _ = Qwen4ExpNGramEmbedding._make_vocab_layout(
        ngram_vocab_size_base=8, ngram_heads=HEADS, ple_dense_layer_id=0
    )
    mult = Qwen4ExpNGramEmbedding._make_layer_multipliers(
        ngram_size=2, unigram_vocab_size=64, seed=1234, ple_dense_layer_id=0
    )
    return {
        "head_offsets": torch.tensor(offsets),
        "head_vocab_sizes": torch.tensor(sizes),
        "layer_multipliers": torch.tensor(mult),
    }


def _save_exl3_checkpoint(path: Path, **override: torch.Tensor) -> torch.Tensor:
    """Save an EXL3 n-gram file (single trellis); return the trellis."""
    buffers = _computed_buffers()
    rows = int(buffers["head_vocab_sizes"].sum())
    gen = torch.Generator().manual_seed(0)
    trellis = torch.randint(
        -(2**15), 2**15, (rows, WORDS), dtype=torch.int16, generator=gen
    )
    tensors = {
        "trellis": trellis,
        "head_bias": torch.randn(HEADS, HEAD_DIM, generator=gen).half(),
        **buffers,
    }
    tensors.update(override)
    save_file({f"{PREFIX}.{k}": v for k, v in tensors.items()}, path)
    return trellis


def _build(monkeypatch, path: Path, **kwargs) -> Qwen4ExpNGramEmbedding:
    return _make_ple_from_checkpoint(
        monkeypatch,
        path,
        "exl3",
        disk_offload=True,
        reader="buffered",
        quant_config=Exl3Config(),
        embed_dim=HEADS * HEAD_DIM,
        **kwargs,
    )


def test_exl3_config_selects_exl3_method_and_autoround_keeps_fp8() -> None:
    prefix = "t.ngram_embedding"
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(Exl3Config(), prefix),
        Qwen4ExpPLEExl3EmbeddingMethod,
    )
    fp8 = Fp8Config(is_checkpoint_fp8_serialized=True)
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(fp8, prefix),
        Qwen4ExpPLEFp8EmbeddingMethod,
    )
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(None, prefix, "nvfp4"),
        Qwen4ExpPLENvFp4EmbeddingMethod,
    )


def test_single_trellis_is_one_shard_read_at_row_offsets(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ngram_embedding.safetensors"
    trellis = _save_exl3_checkpoint(path)
    module = _build(monkeypatch, path)
    embedding = module.ngram_embedding
    assert isinstance(embedding, Qwen4ExpPLEDiskOffloadEmbedding)
    # The table never lands in memory; only the row width is known.
    assert embedding.weight.numel() == 0
    assert embedding.weight.shape[1] == WORDS
    assert embedding._distinct_rows["weight"].shape[1] == 122
    # The one source starts at the trellis data; row r sits at base + r * 122.
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    start = 8 + header_len + header[f"{PREFIX}.trellis"]["data_offsets"][0]
    fds, bases = embedding._sources["weight"]
    assert fds.numel() == 1 and bases.tolist() == [start]
    ids = torch.tensor([[0, 11], [23, 5], [11, 0]])
    embedding.copy_ids_to_host(ids)
    embedding.stage_rows(3)
    staged = embedding._planes["weight"][0][:3]
    assert torch.equal(staged, trellis[ids])


def test_staged_rows_decode_gathered_rows_with_head_bias(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ngram_embedding.safetensors"
    trellis = _save_exl3_checkpoint(path)
    module = _build(monkeypatch, path)
    embedding = module.ngram_embedding
    calls = []

    def ngram_dequant(packed, K, heads, aux, out, rotate):
        calls.append((packed.clone(), K, heads.clone(), aux, out, rotate))
        out.fill_(3.0)

    monkeypatch.setitem(
        sys.modules, "exllamav3_ext", SimpleNamespace(ngram_dequant=ngram_dequant)
    )
    ids = torch.tensor([[0, 11], [23, 5], [11, 0]])
    embedding.copy_ids_to_host(ids)
    embedding.stage_rows(3)
    rows = embedding.staged_rows(3)
    packed, K, heads, aux, out, rotate = calls[0]
    assert torch.equal(packed, trellis[ids].reshape(6, WORDS))
    assert K == 6 and rotate is False
    assert heads.dtype == torch.int32 and heads.tolist() == [0, 1] * 3
    assert aux is embedding.head_bias and aux.dtype == torch.half
    assert out.shape == (6, HEAD_DIM) and out.dtype == torch.half
    assert rows.shape == (3, HEADS * HEAD_DIM) and rows.dtype == torch.bfloat16
    assert bool((rows == 3.0).all())
    embedding.staged_rows(2)
    # The output buffer is fixed, so a graph can replay the decode.
    assert calls[1][4].data_ptr() == out.data_ptr()
    assert calls[1][0].shape == (4, WORDS)


def test_head_bias_is_loaded_from_the_checkpoint(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ngram_embedding.safetensors"
    bias = torch.randn(HEADS, HEAD_DIM).half()
    _save_exl3_checkpoint(path, head_bias=bias)
    module = _build(monkeypatch, path)
    assert torch.equal(module.ngram_embedding.head_bias, bias)


@pytest.mark.parametrize(
    "name, buffer",
    [
        ("head_offsets", "ngram_heads_offsets"),
        ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
        ("layer_multipliers", "layer_multipliers"),
    ],
)
def test_small_buffers_must_match_computed_ones(
    monkeypatch, tmp_path, name, buffer
) -> None:
    path = tmp_path / "ngram_embedding.safetensors"
    _save_exl3_checkpoint(path, **{name: _computed_buffers()[name] + 1})
    with pytest.raises(ValueError, match=buffer):
        _build(monkeypatch, path)
