# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runs the Python body of a Triton kernel on numpy arrays, so that its arithmetic
can be checked without a GPU. Covers only what the SM80 FP8 kernels use."""

from __future__ import annotations

import itertools
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

BF16 = "bf16"


class Tile(np.ndarray):
    """An array with Triton's `.to`. Results stay tiles, scalars included."""

    def __array_wrap__(
        self, array: np.ndarray, context: Any = None, return_scalar: bool = False
    ) -> Tile:
        return np.asarray(array).view(Tile)

    def to(self, dtype: Any, bitcast: bool = False) -> Tile:
        if dtype is BF16:
            assert not bitcast and self.dtype == np.float32
            finite = np.asarray(self)[np.isfinite(self)]
            assert not (finite.view(np.uint32) & 0xFFFF).any(), "not exact in BF16"
            return self
        return (self.view(dtype) if bitcast else self.astype(dtype)).view(Tile)


def tile(value: Any, dtype: Any = None) -> Tile:
    return np.asarray(value, dtype=dtype).view(Tile)


class Pointer:
    def __init__(self, memory: np.ndarray, offsets: Any = 0) -> None:
        self.memory, self.offsets = memory, offsets

    def __add__(self, offsets: Any) -> Pointer:
        return Pointer(self.memory, self.offsets + np.asarray(offsets))


def _load(pointer: Pointer, mask: Any = True, other: Any = 0) -> Tile:
    offsets, mask = np.broadcast_arrays(pointer.offsets, mask)
    used = offsets[mask]
    assert ((used >= 0) & (used < pointer.memory.size)).all(), "read out of bounds"
    out = np.full(offsets.shape, other, dtype=pointer.memory.dtype)
    out[mask] = pointer.memory[used]
    return tile(out)


def _store(pointer: Pointer, value: Any, mask: Any = True) -> None:
    offsets, value, mask = np.broadcast_arrays(pointer.offsets, value, mask)
    used = offsets[mask]
    assert ((used >= 0) & (used < pointer.memory.size)).all(), "write out of bounds"
    pointer.memory[used] = value[mask]


def make_tl(program_id: tuple[int, ...] = (0, 0)) -> SimpleNamespace:
    return SimpleNamespace(
        uint8=np.uint8,
        uint32=np.uint32,
        int32=np.int32,
        int64=np.int64,
        float32=np.float32,
        bfloat16=BF16,
        program_id=lambda axis: tile(program_id[axis], np.int32),
        arange=lambda start, end: tile(np.arange(start, end, dtype=np.int32)),
        full=lambda shape, value, dtype: tile(np.full(shape, value, dtype)),
        where=lambda cond, a, b: tile(np.where(cond, a, b)),
        minimum=lambda a, b: tile(np.minimum(a, b)),
        maximum=lambda a, b: tile(np.maximum(a, b)),
        sum=lambda a, axis: tile(np.sum(a, axis=axis)),
        trans=lambda a: a.T,
        dot=lambda a, b, out_dtype: tile(np.matmul(a, b), out_dtype),
        load=_load,
        store=_store,
    )


class NumpyKernel:
    """Stands in for a `@triton.jit` kernel and runs one program at a time."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str):
        self.monkeypatch, self.module = monkeypatch, module
        self.body = getattr(module, name).fn

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        def run(*args: Any, num_warps: int, num_stages: int, **constants: Any) -> None:
            args = tuple(
                Pointer(arg.numpy().reshape(-1))
                if isinstance(arg, torch.Tensor)
                else tile(arg, np.int32)
                for arg in args
            )
            for program_id in itertools.product(*map(range, grid)):
                self.monkeypatch.setattr(self.module, "tl", make_tl(program_id))
                self.body(*args, **constants)

        return run
