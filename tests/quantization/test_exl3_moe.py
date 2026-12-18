# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the exl3 MoE method (fake tensors, fake `exllamav3_ext`)."""

import sys
import types

import pytest
import torch

from vllm.model_executor.layers.quantization.exl3 import Exl3Config
from vllm.model_executor.layers.quantization.exl3_moe import Exl3MoEMethod

HIDDEN, INTER, K = 32, 16, 2
PROJ_SHARD = {"gate": "w1", "up": "w3", "down": "w2"}
PROJ_SHAPE = {"gate": (HIDDEN, INTER), "up": (HIDDEN, INTER), "down": (INTER, HIDDEN)}
COUNT, TOKEN, WEIGHT = 2, 3, 4  # exl3_moe positional args
PTR_TABLES = {"gate": 13, "up": 16, "down": 19}  # (trellis, suh, svh) from here


class FakeExt:
    def __init__(self):
        self.calls = []

    def exl3_moe_max_concurrency(self, device):
        return 2

    def exl3_moe(self, *args):
        self.calls.append(tuple(a.clone() if torch.is_tensor(a) else a for a in args))


@pytest.fixture
def ext(monkeypatch):
    fake = FakeExt()
    module = types.ModuleType("exllamav3_ext")
    module.exl3_moe_max_concurrency = fake.exl3_moe_max_concurrency
    module.exl3_moe = fake.exl3_moe
    monkeypatch.setitem(sys.modules, "exllamav3_ext", module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return fake


def expert_tensors(proj, tag):
    in_f, out_f = PROJ_SHAPE[proj]
    return {
        "trellis": torch.full(
            (in_f // 16, out_f // 16, 16 * K), tag, dtype=torch.int16
        ),
        "suh": torch.full((in_f,), float(tag), dtype=torch.float16),
        "svh": torch.full((out_f,), float(tag), dtype=torch.float16),
        "mul1": torch.tensor(1, dtype=torch.int32),
    }


def new_layer(num_global, expert_map=None):
    n_local = num_global if expert_map is None else int((expert_map >= 0).sum())
    moe = types.SimpleNamespace(tp_size=1, hidden_dim=HIDDEN)
    method = Exl3MoEMethod(Exl3Config(), moe)
    layer = torch.nn.Module()
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    layer.expert_map = expert_map
    layer._map_global_expert_id_to_local_expert_id = (
        (lambda e: e) if expert_map is None else (lambda e: int(expert_map[e]))
    )
    method.create_weights(layer, n_local, HIDDEN, INTER, torch.float16)
    return method, layer


def load(layer, global_id, proj, tensors):
    group = "w2" if proj == "down" else "w13"
    ok = []
    for name, w in tensors.items():
        p = getattr(layer, f"{group}_{name}")
        ok.append(
            p.weight_loader(
                param=p,
                loaded_weight=w,
                weight_name=f"layers.0.mlp.experts.{group}_{name}",
                shard_id=PROJ_SHARD[proj],
                expert_id=global_id,
                return_success=True,
            )
        )
    return ok


def load_experts(layer, global_ids):
    """Load every proj of each expert, tagging tensors with the expert id."""
    held = {}
    for g in global_ids:
        for proj in PROJ_SHARD:
            held[g, proj] = expert_tensors(proj, g + 1)
            assert all(load(layer, g, proj, held[g, proj]))
    return held


def ptr_table(call, proj):
    return [t.tolist() for t in call[PTR_TABLES[proj] : PTR_TABLES[proj] + 3]]


def expected_ptrs(held, proj, global_ids):
    return [
        [held[g, proj][n].data_ptr() for g in global_ids]
        for n in ("trellis", "suh", "svh")
    ]


def route(tokens, ids):
    topk = len(ids[0])
    topk_ids = torch.tensor(ids, dtype=torch.int32)
    topk_weights = torch.full((tokens, topk), 1.0 / topk)
    return topk_weights, topk_ids


def run_apply(method, layer, x, weights, ids):
    return method.apply(layer, x, weights, ids, None, None)


def test_shuffled_load_lands_in_expert_order(ext):
    method, layer = new_layer(3)
    order = [2, 0, 1]
    held = {}
    for g in order:
        held.update(load_experts(layer, [g]))
    method.process_weights_after_loading(layer)
    x = torch.zeros(1, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(1, [[0, 1]]))
    (call,) = ext.calls
    for proj in PROJ_SHARD:
        assert ptr_table(call, proj) == expected_ptrs(held, proj, [0, 1, 2])


def test_apply_passes_sorted_routing(ext):
    method, layer = new_layer(3)
    load_experts(layer, [0, 1, 2])
    method.process_weights_after_loading(layer)
    x = torch.zeros(2, HIDDEN, dtype=torch.float16)
    out = run_apply(method, layer, x, *route(2, [[2, 0], [0, 1]]))
    (call,) = ext.calls
    assert call[COUNT][:3].tolist() == [2, 1, 1]
    assert int(call[COUNT].sum()) == 2 * 2
    # rows grouped by expert: e0 <- tokens {0, 1}, e1 <- {1}, e2 <- {0}
    assert sorted(call[TOKEN][:2].tolist()) == [0, 1]
    assert call[TOKEN][2:4].tolist() == [1, 0]
    assert call[WEIGHT].dtype == torch.float16
    assert out.shape == x.shape and out.dtype == x.dtype


def test_non_local_expert_is_rejected(ext):
    expert_map = torch.tensor([-1, -1, 0, 1], dtype=torch.long)
    method, layer = new_layer(4, expert_map)
    assert not any(load(layer, 0, "gate", expert_tensors("gate", 1)))
    held = load_experts(layer, [2, 3])
    method.process_weights_after_loading(layer)
    run_apply(
        method, layer, torch.zeros(1, HIDDEN, dtype=torch.float16), *route(1, [[0, 2]])
    )
    (call,) = ext.calls
    assert ptr_table(call, "gate") == expected_ptrs(held, "gate", [2, 3])
    assert call[COUNT].tolist() == [1, 0, 1]  # expert 0 (non-local) -> sentinel


def test_prefill_is_tiled_to_128_rows_per_expert(ext):
    method, layer = new_layer(2)
    load_experts(layer, [0, 1])
    method.process_weights_after_loading(layer)
    tokens = 300
    x = torch.zeros(tokens, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(tokens, [[0, 1]] * tokens))
    assert len(ext.calls) > 1
    seen = {0: [], 1: []}
    for call in ext.calls:
        count = call[COUNT].tolist()
        assert max(count[:2]) <= 128
        start = 0
        for e in (0, 1):
            seen[e] += call[TOKEN][start : start + count[e]].tolist()
            start += count[e]
    for e in (0, 1):
        assert sorted(seen[e]) == list(range(tokens))


def test_padded_prefill_routes_every_real_token(ext):
    method, layer = new_layer(4)
    load_experts(layer, [0, 1, 2, 3])
    method.process_weights_after_loading(layer)
    real, padded = 130, 256
    ids = [[0, 1, 2, 3]] * real + [[-1] * 4] * (padded - real)
    x = torch.zeros(padded, HIDDEN, dtype=torch.float16)

    run_apply(method, layer, x, *route(padded, ids))

    seen = {e: [] for e in range(4)}
    for call in ext.calls:
        count = call[COUNT].tolist()
        start = 0
        for e in range(4):
            seen[e] += call[TOKEN][start : start + count[e]].tolist()
            start += count[e]
    for e in range(4):
        assert sorted(seen[e]) == list(range(real))
