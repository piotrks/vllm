# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the exl3 MoE method (fake tensors, fake `exllamav3_ext`)."""

import gc
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm.model_executor.layers.quantization import exl3_moe
from vllm.model_executor.layers.quantization.exl3 import Exl3Config, KernelPolicy
from vllm.model_executor.layers.quantization.exl3_moe import Exl3MoEMethod

HIDDEN, INTER, K = 32, 16, 2
PROJ_SHARD = {"gate": "w1", "up": "w3", "down": "w2"}
PROJ_SHAPE = {"gate": (HIDDEN, INTER), "up": (HIDDEN, INTER), "down": (INTER, HIDDEN)}
COUNT, TOKEN, WEIGHT = 2, 3, 4  # exl3_moe positional args
SLOTS, BASE, COUNT_LO, COUNT_HI, M_TILE = 31, 32, 33, 34, 35
CAP = exl3_moe._ROW_CAP
ROW_TIERS = [(1, 16, 16), (17, 32, 32), (33, CAP, 64)]
PTR_TABLES = {"gate": 13, "up": 16, "down": 19}  # (trellis, suh, svh) from here
# exl3_moe_coop positional args
SEL, RW, MIN_E, MAX_E, HI, COOP_TABLES, SCRATCH, OUT = 1, 2, 3, 4, 5, 6, 27, 34


class FakeExt:
    def __init__(self):
        self.calls = []
        self.coop_calls = []
        self.processed = []  # (expert, rows, m_tile)
        self.tokens = {}  # expert -> tokens it ran

    def exl3_moe_max_concurrency(self, device):
        return 2

    def exl3_moe(self, *args):
        """Records the call; runs the experts inside [count_lo, count_hi] only."""
        self.calls.append(tuple(a.clone() if torch.is_tensor(a) else a for a in args))
        xh, count, tok, wgt, slots, base = (
            args[0],
            args[COUNT],
            args[TOKEN],
            args[WEIGHT],
            args[SLOTS],
            args[BASE],
        )
        start = 0
        for e in range(len(count) - 1):  # the last entry = not local
            c = int(count[e])
            if args[COUNT_LO] <= c <= args[COUNT_HI]:
                rows = slice(start, start + c)
                b = int(base[e])
                slots[b : b + c] = xh[tok[rows]].float() * wgt[rows, None].float()
                self.tokens.setdefault(e, []).extend(tok[rows].tolist())
                self.processed.append((e, c, args[M_TILE]))
            start += c

    def exl3_moe_gather(self, out, slots, expert, pos, start, base, kind, wgt):
        """Adds each token's slots; ids past the expert tables have no slot."""
        topk = len(expert) // len(out)
        for i, e in enumerate(expert.tolist()):
            if 0 <= e < len(kind) and kind[e]:
                out[i // topk] += slots[base[e] + pos[i] - start[e]]

    def exl3_moe_coop(self, *args):
        self.coop_calls.append(args)


@pytest.fixture
def ext(monkeypatch):
    fake = FakeExt()
    module = types.ModuleType("exllamav3_ext")
    module.exl3_moe_max_concurrency = fake.exl3_moe_max_concurrency
    module.exl3_moe = fake.exl3_moe
    module.exl3_moe_gather = fake.exl3_moe_gather
    module.exl3_moe_coop = fake.exl3_moe_coop
    monkeypatch.setitem(sys.modules, "exllamav3_ext", module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(exl3_moe, "_COOP_ROWS", 0)  # tests below cover exl3_moe
    return fake


@pytest.fixture
def coop(ext, monkeypatch):
    monkeypatch.setattr(exl3_moe, "_COOP_ROWS", 32)
    return ext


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


def expected_ptrs(layer, held, proj, global_ids):
    """Pointers of the processed tensors, each checked against the loaded expert."""
    out = []
    for n in ("trellis", "suh", "svh"):
        row = []
        for local, g in enumerate(global_ids):
            t = layer.exl3_experts[local][proj, n]
            assert torch.equal(t, held[g, proj][n])
            row.append(t.data_ptr())
        out.append(row)
    return out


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
    call = ext.calls[0]  # tiers differ only in count_lo/count_hi/m_tile
    for proj in PROJ_SHARD:
        assert ptr_table(call, proj) == expected_ptrs(layer, held, proj, [0, 1, 2])


def test_experts_of_one_tensor_share_one_storage(ext):
    method, layer = new_layer(3)
    held = load_experts(layer, [2, 0, 1])
    method.process_weights_after_loading(layer)
    x = torch.zeros(1, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(1, [[0, 1]]))
    call = ext.calls[0]  # tiers differ only in count_lo/count_hi/m_tile
    for proj in PROJ_SHARD:
        for n, name in enumerate(("trellis", "suh", "svh")):
            views = [layer.exl3_experts[g][proj, name] for g in range(3)]
            for g, t in enumerate(views):
                assert torch.equal(t, held[g, proj][name])
            assert len({t.untyped_storage().data_ptr() for t in views}) == 1
            assert ptr_table(call, proj)[n] == [t.data_ptr() for t in views]


def test_loaded_layer_lets_go_of_the_weight_file(ext, tmp_path):
    """1 tensor left on the CPU keeps its whole file mapped, so its RAM stays used."""
    path = str(tmp_path / "model.safetensors")
    tensors = {p: expert_tensors(p, 1) for p in PROJ_SHARD}
    save_file({f"{p}.{n}": t for p in tensors for n, t in tensors[p].items()}, path)
    method, layer = new_layer(1)
    with safe_open(path, framework="pt") as f:
        for p, names in tensors.items():
            load(layer, 0, p, {n: f.get_tensor(f"{p}.{n}") for n in names})
    assert path in Path("/proc/self/maps").read_text()
    method.process_weights_after_loading(layer)
    gc.collect()
    assert path not in Path("/proc/self/maps").read_text()


def test_experts_with_different_bitrates_are_rejected(ext):
    method, layer = new_layer(2)
    load_experts(layer, [0, 1])
    wide = layer.exl3_experts[1]["down", "trellis"]
    layer.exl3_experts[1]["down", "trellis"] = torch.cat([wide, wide], dim=-1)
    with pytest.raises(NotImplementedError, match="down: experts differ in bitrate"):
        method.process_weights_after_loading(layer)


def test_apply_passes_sorted_routing(ext):
    method, layer = new_layer(3)
    load_experts(layer, [0, 1, 2])
    method.process_weights_after_loading(layer)
    x = torch.zeros(2, HIDDEN, dtype=torch.float16)
    out = run_apply(method, layer, x, *route(2, [[2, 0], [0, 1]]))
    call = ext.calls[0]  # tiers differ only in count_lo/count_hi/m_tile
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
    call = ext.calls[0]  # tiers differ only in count_lo/count_hi/m_tile
    assert ptr_table(call, "gate") == expected_ptrs(layer, held, "gate", [2, 3])
    assert call[COUNT].tolist() == [1, 0, 1]  # expert 0 (non-local) -> sentinel


def test_prefill_is_tiled_to_the_row_cap_per_expert(ext):
    method, layer = new_layer(2)
    load_experts(layer, [0, 1])
    method.process_weights_after_loading(layer)
    tokens = CAP + 44
    x = torch.zeros(tokens, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(tokens, [[0, 1]] * tokens))
    assert len(ext.calls) > 1
    assert max(int(c[COUNT][:2].max()) for c in ext.calls) <= CAP
    for e in (0, 1):
        assert sorted(ext.tokens[e]) == list(range(tokens))


def test_padded_prefill_routes_every_real_token(ext):
    method, layer = new_layer(4)
    load_experts(layer, [0, 1, 2, 3])
    method.process_weights_after_loading(layer)
    real, padded = CAP + 2, 2 * CAP
    ids = [[0, 1, 2, 3]] * real + [[-1] * 4] * (padded - real)
    x = torch.zeros(padded, HIDDEN, dtype=torch.float16)

    run_apply(method, layer, x, *route(padded, ids))

    for e in range(4):
        assert sorted(ext.tokens[e]) == list(range(real))


def tile_layer(n):
    method, layer = new_layer(n)
    load_experts(layer, range(n))
    method.process_weights_after_loading(layer)
    return method, layer


def test_row_tiers_cover_every_row_count_once(ext):
    method, layer = tile_layer(4)
    for tokens in (3, CAP + 44):  # one row group, several
        ext.calls.clear()
        x = (torch.arange(1, tokens * HIDDEN + 1) / 8192).half().view(tokens, -1)
        weights, ids = route(tokens, [[0, 1, 2, 3]] * tokens)
        out = run_apply(method, layer, x, weights, ids)
        tiers = sorted({(c[COUNT_LO], c[COUNT_HI], c[M_TILE]) for c in ext.calls})
        assert tiers == ROW_TIERS
        assert tiers[0][0] == 1 and tiers[-1][1] == CAP
        assert all(a[1] + 1 == b[0] for a, b in zip(tiers, tiers[1:]))
        assert torch.equal(out, x)  # 4 * 1/4 * x


@pytest.mark.parametrize(
    "rows, m_tile", [(1, 16), (16, 16), (17, 32), (32, 32), (33, 64), (CAP, 64)]
)
def test_expert_runs_once_in_the_tile_of_its_row_count(ext, rows, m_tile):
    method, layer = tile_layer(2)
    x = torch.ones(rows, HIDDEN, dtype=torch.float16)
    out = run_apply(method, layer, x, *route(rows, [[0]] * rows))
    assert ext.processed == [(0, rows, m_tile)]
    assert torch.equal(out.float(), x.float() * 1.0)


def coop_layer(expert_map=None):
    n = 4 if expert_map is None else int((expert_map >= 0).sum())
    method, layer = new_layer(4, expert_map)
    held = load_experts(layer, [2, 3] if expert_map is not None else range(n))
    method.process_weights_after_loading(layer)
    return method, layer, held


def test_decode_batch_runs_coop_with_ep_range(coop):
    expert_map = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)  # EP rank 1 of 2
    method, layer, held = coop_layer(expert_map)
    x = torch.zeros(6, HIDDEN, dtype=torch.float16)
    weights, ids = route(6, [[0, 2], [3, 1]] * 3)
    out = run_apply(method, layer, x, weights, ids)
    assert not coop.calls
    (call,) = coop.coop_calls
    assert (call[MIN_E], call[MAX_E], call[HI]) == (2, 4, HIDDEN)
    assert call[SEL].dtype == torch.long
    assert call[SEL].tolist() == ids.tolist()  # global ids; the kernel subtracts min
    assert call[RW].dtype == torch.float16
    tables = call[COOP_TABLES : COOP_TABLES + 9]
    want = [
        t for p in ("gate", "up", "down") for t in expected_ptrs(layer, held, p, [2, 3])
    ]
    assert [t.tolist() for t in tables] == want
    assert out.shape == x.shape and out.dtype == x.dtype


@pytest.mark.parametrize(
    "moe_bf16, x_dtype",
    [(True, torch.bfloat16), (True, torch.float16), (False, torch.bfloat16)],
)
def test_bf16_io_ext_takes_router_dtypes_and_writes_bf16(
    coop, monkeypatch, moe_bf16, x_dtype
):
    policy = KernelPolicy(5, moe_bf16, False)
    monkeypatch.setattr(exl3_moe, "kernel_policy", lambda dev: policy)
    method, layer, _ = coop_layer()
    x = torch.zeros(2, HIDDEN, dtype=x_dtype)
    out = run_apply(method, layer, x, *route(2, [[0, 1], [2, 3]]))
    (call,) = coop.coop_calls
    native = moe_bf16 and x_dtype == torch.bfloat16  # it writes bf16 or fp32, not fp16
    assert call[0].dtype == (torch.bfloat16 if native else torch.float16)
    assert call[SEL].dtype == (torch.int32 if native else torch.long)
    assert call[RW].dtype == (torch.float32 if native else torch.float16)
    assert call[OUT].dtype == (torch.bfloat16 if native else torch.float32)
    assert (call[OUT] is out) == native  # bf16: no copy out of the scratch
    assert out.shape == x.shape and out.dtype == x_dtype


def test_decode_without_ep_filters_every_expert(coop):
    method, layer, _ = coop_layer()
    x = torch.zeros(1, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(1, [[0, 3]]))
    (call,) = coop.coop_calls
    assert (call[MIN_E], call[MAX_E]) == (0, 4)  # -1 padding must not index tables


def test_coop_scratch_is_reused(coop):
    method, layer, _ = coop_layer()
    x = torch.zeros(2, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(2, [[0, 1], [2, 3]]))
    run_apply(method, layer, x, *route(2, [[1, 0], [3, 2]]))
    a, b = coop.coop_calls
    assert [t.data_ptr() for t in a[SCRATCH : OUT + 1]] == [
        t.data_ptr() for t in b[SCRATCH : OUT + 1]
    ]


def test_prefill_batch_keeps_exl3_moe(coop):
    method, layer, _ = coop_layer()
    x = torch.zeros(64, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(64, [[0, 1]] * 64))
    assert not coop.coop_calls
    assert coop.calls


def test_scattered_experts_keep_exl3_moe(coop):
    expert_map = torch.tensor([0, -1, 1, -1], dtype=torch.int32)  # round-robin
    method, layer = new_layer(4, expert_map)
    load_experts(layer, [0, 2])
    method.process_weights_after_loading(layer)
    x = torch.zeros(2, HIDDEN, dtype=torch.float16)
    run_apply(method, layer, x, *route(2, [[0, 2], [1, 3]]))
    assert not coop.coop_calls
    assert coop.calls
