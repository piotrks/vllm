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
from vllm.model_executor.layers.quantization import exl3, get_quantization_config
from vllm.model_executor.layers.quantization.exl3 import (
    Exl3Config,
    Exl3LinearMethod,
    Exl3LMHeadMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.reload.meta import capture_layer_to_meta
from vllm.models.qwen4_exp.nvidia import model as qwen4_exp

# Checkpoint-style names (Qwen3.8-Flash-Next-4.05bpw headers).
CKPT = "model.language_model."
L0 = CKPT + "layers.0."
L3 = CKPT + "layers.3."
TRELLIS_MODULES = {
    L0 + "linear_attn.in_proj_qkv",
    L0 + "linear_attn.in_proj_z",
    L0 + "linear_attn.out_proj",
    L0 + "mlp.shared_expert.gate_proj",
    L0 + "mlp.shared_expert.up_proj",
    L0 + "mlp.shared_expert.down_proj",
    L3 + "self_attn.q_proj",
    L3 + "self_attn.k_proj",
    L3 + "self_attn.v_proj",
    L3 + "self_attn.o_proj",
    L3 + "self_attn.indexer.index_qk_proj",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.v_proj",
    "mtp.layers.0.self_attn.indexer.index_qk_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "model.language_model.layers.0.mlp.experts.0.gate_proj",
    "mtp.layers.0.mlp.shared_expert.up_proj",
    "mtp.fc_embedding",
    "mtp.fc_hidden",
    "lm_head",
}
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "kv_proj": ["key_proj", "value_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
QCFG = {"quant_method": "exl3", "bits": 4.05, "head_bits": 6, "codebook": "mul1"}
# vLLM module prefixes of Qwen4ExpForConditionalGeneration.
LM = "language_model."


def make_config(modules=TRELLIS_MODULES):
    assert isinstance(Exl3Config.from_config(QCFG), Exl3Config)
    cfg = Exl3Config(modules)
    cfg.packed_modules_mapping = PACKED
    return cfg


def fake(cls):
    return object.__new__(cls)


def test_config_parses_and_routes_qfn_modules_by_trellis():
    assert get_quantization_config("exl3") is Exl3Config
    cfg = make_config()
    quantized = [
        (QKVParallelLinear, LM + "model.layers.3.self_attn.qkv_proj"),
        (RowParallelLinear, LM + "model.layers.3.self_attn.o_proj"),
        (ReplicatedLinear, LM + "model.layers.3.self_attn.indexer.index_qk_proj"),
        (MergedColumnParallelLinear, LM + "model.layers.0.linear_attn.in_proj_qkvz"),
        (RowParallelLinear, LM + "model.layers.0.linear_attn.out_proj"),
        (
            MergedColumnParallelLinear,
            LM + "model.layers.0.mlp.shared_expert.gate_up_proj",
        ),
        (RowParallelLinear, LM + "model.layers.0.mlp.shared_expert.down_proj"),
        (QKVParallelLinear, "model.layers.3.self_attn.qkv_proj"),
    ]
    for cls, prefix in quantized:
        method = cfg.get_quant_method(fake(cls), prefix)
        assert isinstance(method, Exl3LinearMethod), prefix
    head = cfg.get_quant_method(fake(ParallelLMHead), LM + "lm_head")
    assert isinstance(head, Exl3LMHeadMethod)


def test_modules_without_trellis_stay_unquantized():
    cfg = make_config()
    plain = [
        (ReplicatedLinear, LM + "model.layers.0.mlp.gate"),
        (ReplicatedLinear, LM + "model.layers.0.mlp.shared_expert_gate"),
        (ReplicatedLinear, LM + "model.layers.0.mlp_hyper_connection.hc_proj"),
        (ReplicatedLinear, LM + "model.layers.0.attn_hyper_connection.hc_proj"),
        (MergedColumnParallelLinear, LM + "model.layers.0.ple.kv_proj"),
        (ReplicatedLinear, LM + "model.layers.0.ple.key_proj"),
        (MergedColumnParallelLinear, LM + "model.layers.0.linear_attn.in_proj_ba"),
        (LinearBase, "visual.blocks.0.attn.qkv"),
        (QKVParallelLinear, LM + "model.layers.0.self_attn.qkv_proj"),
    ]
    for cls, prefix in plain:
        method = cfg.get_quant_method(fake(cls), prefix)
        assert isinstance(method, UnquantizedLinearMethod), prefix
    embed = cfg.get_quant_method(fake(ParallelLMHead), LM + "model.embed_tokens")
    assert type(embed) is UnquantizedEmbeddingMethod


def test_mtp_modules_route_after_draft_layer_remap():
    from vllm.models.qwen4_exp.nvidia.mtp import _remap_quantized_layers

    cfg = make_config()
    cfg.quantized_layers = _remap_quantized_layers(cfg.quantized_layers, 48)
    quantized = [
        (QKVParallelLinear, "mtp.layers.48.self_attn.qkv_proj"),
        (ReplicatedLinear, "mtp.layers.48.self_attn.indexer.index_qk_proj"),
        (
            MergedColumnParallelLinear,
            "mtp.layers.48.mlp.shared_expert.gate_up_proj",
        ),
        (ColumnParallelLinear, "mtp.fc_embedding"),
        (ColumnParallelLinear, "mtp.fc_hidden"),
    ]
    for cls, prefix in quantized:
        method = cfg.get_quant_method(fake(cls), prefix)
        assert isinstance(method, Exl3LinearMethod), prefix
    for prefix in (
        "mtp.layers.48.self_attn.o_proj",
        "mtp.layers.0.self_attn.qkv_proj",
    ):
        method = cfg.get_quant_method(fake(RowParallelLinear), prefix)
        assert isinstance(method, UnquantizedLinearMethod), prefix


def test_mtp_names_do_not_quantize_main_layers():
    cfg = make_config({f"mtp.layers.0.self_attn.{p}_proj" for p in "qkv"})
    method = cfg.get_quant_method(
        fake(QKVParallelLinear), LM + "model.layers.0.self_attn.qkv_proj"
    )
    assert isinstance(method, UnquantizedLinearMethod)


def test_routed_experts_use_exl3_moe_method(monkeypatch):
    class FakeMoEMethod:
        def __init__(self, quant_config, moe):
            self.args = (quant_config, moe)

    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.exl3_moe",
        types.SimpleNamespace(Exl3MoEMethod=FakeMoEMethod),
    )
    cfg = make_config()
    layer = fake(RoutedExperts)
    layer.moe_config = object()
    method = cfg.get_quant_method(layer, LM + "model.layers.0.mlp.experts")
    assert isinstance(method, FakeMoEMethod)
    assert method.args == (cfg, layer.moe_config)


def test_bf16_routed_experts_stay_unquantized(monkeypatch):
    monkeypatch.setattr(
        exl3, "UnquantizedFusedMoEMethod", lambda moe: ("unquantized", moe)
    )
    cfg = make_config()
    layer = fake(RoutedExperts)
    layer.moe_config = object()

    method = cfg.get_quant_method(layer, LM + "model.layers.9.mlp.experts")

    assert method == ("unquantized", layer.moe_config)


@pytest.mark.parametrize("allowed", [True, False])
def test_deferred_shared_expert_streams_only_if_the_method_allows(monkeypatch, allowed):
    stream = object()

    def parent_init(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.defer_shared_add = True
        self.shared_expert = torch.nn.Identity()
        self.replicate_shared_expert = False
        self.experts = types.SimpleNamespace(
            _quant_method=types.SimpleNamespace(allows_shared_experts_stream=allowed)
        )

    monkeypatch.setattr(qwen4_exp.Qwen3NextSparseMoeBlock, "__init__", parent_init)
    monkeypatch.setattr(qwen4_exp, "aux_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)
    text_config = types.SimpleNamespace(shared_expert_intermediate_size=8)
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_text_config=text_config)
    )

    block = qwen4_exp.Qwen4ExpSparseMoeBlock(vllm_config)

    assert block._shared_stream is (stream if allowed else None)


def _new_layer(method, in_f, out_sizes, full_in=None, full_out=None, rank=0, size=1):
    layer = torch.nn.Module()
    layer.tp_rank, layer.tp_size = rank, size  # as LinearBase sets them
    method.create_weights(
        layer,
        in_f,
        out_sizes,
        full_in or in_f,
        full_out or sum(out_sizes),
        torch.float16,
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


def _numbered(in_f, out_f, k=1):
    """Checkpoint tensors whose every element is distinct."""
    trellis = torch.arange(in_f * out_f * k // 16, dtype=torch.int32) % 30000
    return {
        "trellis": trellis.to(torch.int16).view(in_f // 16, out_f // 16, 16 * k),
        "suh": torch.arange(in_f, dtype=torch.float16),
        "svh": torch.arange(out_f, dtype=torch.float16),
        "mul1": torch.tensor(1, dtype=torch.int32),
    }


def _loaded_parts(method, layer, shards):
    for sid, tensors in shards:
        _load(layer, sid, tensors)
    method.process_weights_after_loading(layer)
    return layer.exl3_parts


def test_column_parallel_rank_keeps_its_output_blocks():
    method = Exl3LinearMethod(make_config())
    full = _numbered(128, 512)
    layer = _new_layer(method, 128, [256], full_out=512, rank=1, size=2)

    (part,) = _loaded_parts(method, layer, [(None, full)])

    assert torch.equal(part.trellis.cpu(), full["trellis"][:, 16:32])
    assert part.trellis.is_contiguous()  # the kernel reads it densely
    assert torch.equal(part.svh.cpu(), torch.arange(256, 512, dtype=torch.float16))
    assert torch.equal(part.suh.cpu(), full["suh"])


def test_reload_metadata_does_not_keep_the_loaded_tensors():
    """The recorded copy shares the stash, and 1 tensor keeps a weight file mapped."""
    method = Exl3LinearMethod(make_config())
    layer = _new_layer(method, 32, [128])
    params, _ = capture_layer_to_meta(layer)
    _load(layer, None, _shard_tensors(32, 128, 5, 1))
    method.process_weights_after_loading(layer)
    assert [params[n].shards for n in exl3._TENSORS] == [{}] * 4


def test_dropped_layer_is_freed_without_the_cycle_collector():
    """A dropped head (MTP drafter's lm_head) must free its memory at `del`."""
    import gc
    import weakref

    layer = _new_layer(Exl3LinearMethod(make_config()), 128, [256], full_out=512)
    ref = weakref.ref(layer)
    gc.disable()
    try:
        del layer
        assert ref() is None
    finally:
        gc.enable()


def test_row_parallel_rank_keeps_its_input_blocks():
    method = Exl3LinearMethod(make_config())
    full = _numbered(512, 128)
    layer = _new_layer(method, 256, [128], full_in=512, rank=1, size=2)

    (part,) = _loaded_parts(method, layer, [(None, full)])

    assert torch.equal(part.trellis.cpu(), full["trellis"][16:32])
    assert torch.equal(part.suh.cpu(), torch.arange(256, 512, dtype=torch.float16))
    assert torch.equal(part.svh.cpu(), full["svh"])


def test_fused_checkpoint_tensor_keeps_each_sub_shard_slice():
    # GDN in_proj_qkv -> in_proj_qkvz shards (0, 1, 2): q 256, k 256, v 512.
    method = Exl3LinearMethod(make_config())
    full = _numbered(128, 1024)
    layer = _new_layer(method, 128, [128, 128, 256], full_out=1024, rank=1, size=2)

    (part,) = _loaded_parts(method, layer, [((0, 1, 2), full)])

    cols = [*range(128, 256), *range(384, 512), *range(768, 1024)]
    assert torch.equal(part.svh.cpu(), torch.tensor(cols, dtype=torch.float16))
    tiles = [*range(8, 16), *range(24, 32), *range(48, 64)]
    assert torch.equal(part.trellis.cpu(), full["trellis"][:, tiles])


def test_replicated_kv_and_indexer_shards_follow_their_owner_rank():
    # TP 4, 2 KV heads, plus the replicated indexer in shard 3.
    method = Exl3LinearMethod(make_config())
    q, kv, index = _numbered(128, 512), _numbered(128, 256), _numbered(128, 128)
    layer = _new_layer(method, 128, [128] * 4, full_out=2048, rank=2, size=4)
    shards = [("q", q), ("k", kv), ("v", kv), (3, index)]

    parts = _loaded_parts(method, layer, shards)

    svh = [p.svh.cpu() for p in parts]
    assert torch.equal(svh[0], torch.arange(256, 384, dtype=torch.float16))
    assert torch.equal(svh[1], torch.arange(128, 256, dtype=torch.float16))
    assert torch.equal(svh[3], index["svh"])


@pytest.mark.parametrize(
    "in_local, out_local, full_in, full_out",
    [(2560, [320, 320], 2560, 1280), (320, [2560], 640, 2560)],
)
def test_shard_off_hadamard_blocks_raises_at_load(
    in_local, out_local, full_in, full_out
):
    # qfn shared expert at TP 2: 640 / 2 = 320 cuts a 128-wide block.
    method = Exl3LinearMethod(make_config())

    with pytest.raises(NotImplementedError, match="multiples of 128"):
        _new_layer(method, in_local, out_local, full_in, full_out, rank=0, size=2)


def test_misaligned_exl3_shared_expert_is_replicated_under_ep():
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_tp_shard_alignment,
    )
    from vllm.model_executor.models.qwen3_next import (
        _should_replicate_misaligned_shared_expert,
    )

    cfg = make_config()
    down = LM + "model.layers.0.mlp.shared_expert.down_proj"

    alignment = get_tp_shard_alignment(cfg, down)

    assert _should_replicate_misaligned_shared_expert(640, 2, alignment, True, False)
    assert get_tp_shard_alignment(cfg, LM + "model.layers.9.mlp.gate") is None


def test_apply_runs_each_part_and_concatenates(monkeypatch):
    calls = []

    def exl3_gemm(x, trellis, y, suh, xh, svh, shape, mcg, mul1, sms):
        calls.append((mcg, mul1, sms))
        y.fill_(float(suh[0]))
        return 0

    ext = types.SimpleNamespace(exl3_gemm=exl3_gemm, g_get_num_sms=lambda dev: 82)
    monkeypatch.setitem(sys.modules, "exllamav3_ext", ext)
    method = Exl3LinearMethod(make_config())
    layer = _new_layer(method, 32, [128, 128])
    for sid, tag in [(1, 2), (0, 1)]:
        _load(layer, sid, _shard_tensors(32, 128, 4, tag))
    method.process_weights_after_loading(layer)
    out = method.apply(layer, torch.ones(3, 32, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and out.shape == (3, 256)
    assert out[:, :128].eq(1).all() and out[:, 128:].eq(2).all()
    # 8 SMs stay free so a concurrent NCCL kernel cannot stall the GEMM grid
    assert calls == [(False, True, 74), (False, True, 74)]


@pytest.mark.parametrize(
    "cap, rows, want",
    [
        (None, 6, torch.float16),  # unknown arch or no bf16 IO in the ext
        ((8, 6), 5, torch.bfloat16),
        ((8, 9), 12, torch.bfloat16),
        ((8, 6), 4, torch.float16),  # fp32 GEMV rows: it reads fp16 only
    ],
)
def test_apply_casts_to_fp16_unless_bf16_io_tile_gemm(monkeypatch, cap, rows, want):
    io = []

    def exl3_gemm(x, trellis, y, suh, xh, svh, shape, mcg, mul1, sms):
        io.append((x.dtype, y.dtype))
        return 0

    ext = types.SimpleNamespace(exl3_gemm=exl3_gemm, g_get_num_sms=lambda dev: 82)
    monkeypatch.setitem(sys.modules, "exllamav3_ext", ext)
    monkeypatch.setattr(
        exl3, "kernel_policy", lambda dev: exl3._POLICY.get(cap, exl3._DEFAULT_POLICY)
    )
    method = Exl3LinearMethod(make_config())
    layer = _new_layer(method, 32, [128])
    _load(layer, 0, _shard_tensors(32, 128, 4, 1))
    method.process_weights_after_loading(layer)
    out = method.apply(layer, torch.ones(rows, 32, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16 and out.shape == (rows, 128)
    assert io == [(want, want)]


BF16_EXT = {"HAS_BF16_IO": True}
MULTI_EXT = BF16_EXT | {"exl3_gemm_multi": None}


@pytest.mark.parametrize(
    "ext, device, cap, want",
    [
        (MULTI_EXT, "cuda:0", (8, 6), (5, True, True)),
        (MULTI_EXT, "cuda:0", (8, 9), (5, True, True)),
        (BF16_EXT, "cuda:0", (8, 9), (5, True, False)),  # ext without multi
        (MULTI_EXT, "cuda:0", (12, 0), exl3._DEFAULT_POLICY),  # unknown arch
        ({}, "cuda:0", (8, 9), exl3._DEFAULT_POLICY),  # old ext: casts
        (MULTI_EXT, "cpu", (8, 9), exl3._DEFAULT_POLICY),
    ],
)
def test_kernel_policy_per_arch(monkeypatch, ext, device, cap, want):
    monkeypatch.setitem(sys.modules, "exllamav3_ext", types.SimpleNamespace(**ext))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: cap)
    assert exl3.kernel_policy(torch.device(device)) == want


def _fake_kernels(calls):
    """CPU stand-ins for both kernels: y = ((x * suh) @ W(trellis)) * svh."""

    def dense(trellis):
        return trellis[..., 0].float().repeat_interleave(16, 0).repeat_interleave(16, 1)

    def run(x, trellis, suh, svh):
        return (x.float() * suh.float()) @ dense(trellis) * svh.float()

    def reconstruct_had_slice(w, trellis, suh, svh, K, mcg, mul1, n0):
        calls.append(("recon", n0, w.shape[1]))
        cols = dense(trellis)[:, n0 : n0 + w.shape[1]]
        w.copy_(suh.float()[:, None] * cols * svh.float()[: w.shape[1]])

    def hgemm_recon(x, w, y):
        assert x.dtype == w.dtype == y.dtype == torch.float16 and y.stride(-1) == 1
        calls.append(("hgemm", x.shape[0], w.shape[1]))
        y.copy_(x.float() @ w.float())

    def exl3_gemm(x, trellis, y, suh, xh, svh, shape, mcg, mul1, sms):
        calls.append(("gemm", x.dtype, svh.numel()))
        y.copy_(run(x, trellis, suh, svh))

    def exl3_gemm_multi(x, trellis, y, suh, xh, svh, src_n, mcg, mul1, sms):
        assert xh.shape == (len(src_n), *x.shape) and (mcg, mul1, sms) == (0, 1, 74)
        assert trellis.is_contiguous() and x.dtype == y.dtype == xh.dtype
        calls.append(("multi", x.dtype, src_n))
        tiles = [n // 16 for n in src_n]
        sources = zip(trellis.split(tiles, 1), suh.chunk(len(src_n)), svh.split(src_n))
        y.copy_(torch.cat([run(x, *src) for src in sources], -1))

    return types.SimpleNamespace(
        exl3_gemm=exl3_gemm,
        exl3_gemm_multi=exl3_gemm_multi,
        reconstruct_had_slice=reconstruct_had_slice,
        hgemm_recon=hgemm_recon,
        g_get_num_sms=lambda dev: 82,
    )


def _apply_merged(monkeypatch, fuse, shards, rows):
    """(kernel calls, output, parts) of a merged layer of (width, K) shards."""
    calls = []
    monkeypatch.setitem(sys.modules, "exllamav3_ext", _fake_kernels(calls))
    monkeypatch.setattr(
        exl3, "kernel_policy", lambda dev: exl3.KernelPolicy(5, True, fuse)
    )
    gen = torch.Generator().manual_seed(0)
    layer = _new_layer(Exl3LinearMethod(make_config()), 128, [n for n, _ in shards])
    for sid, (n, k) in enumerate(shards):
        tensors = _shard_tensors(128, n, k, sid + 1)
        tensors["trellis"].random_(-3, 4, generator=gen)
        _load(layer, sid, tensors)
    method = Exl3LinearMethod(make_config())
    method.process_weights_after_loading(layer)
    x = torch.randn(rows, 128, generator=gen).to(torch.bfloat16)
    return calls, method.apply(layer, x), layer.exl3_parts


@pytest.mark.parametrize("rows", [1, 3, 6])
@pytest.mark.parametrize("widths", [[640, 640], [2560, 1024], [1536, 256, 256]])
def test_same_bitrate_parts_run_as_one_call(monkeypatch, widths, rows):
    shards = [(n, 6) for n in widths]

    _, want, _ = _apply_merged(monkeypatch, False, shards, rows)
    calls, out, parts = _apply_merged(monkeypatch, True, shards, rows)

    assert calls == [("multi", torch.bfloat16, widths)]
    assert len(parts) == 1  # the per-shard trellises are not kept next to it
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, want, rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize("rows", [256, 2048])
@pytest.mark.parametrize(
    "shards", [[(256, 6)], [(256, 6), (128, 5)], [(1536, 6), (256, 6), (128, 6)]]
)
def test_large_batch_rebuilds_the_weight_and_matches_the_tile_gemm(
    monkeypatch, shards, rows, fuse
):
    monkeypatch.setattr(exl3, "_REBUILD_MIN_ROWS", 10**9)
    _, want, _ = _apply_merged(monkeypatch, fuse, shards, rows)
    monkeypatch.setattr(exl3, "_REBUILD_MIN_ROWS", 256)
    calls, out, parts = _apply_merged(monkeypatch, fuse, shards, rows)

    widths = [n for n, _ in shards]
    fused = len(parts) == 1 and len(widths) > 1
    assert [c[0] for c in calls] == ["recon", "hgemm"] * len(widths)
    assert [c[2] for c in calls if c[0] == "hgemm"] == widths
    assert [c[1] for c in calls if c[0] == "recon"] == (
        [sum(widths[:i]) for i in range(len(widths))] if fused else [0] * len(widths)
    )
    assert out.dtype == torch.bfloat16 and out.shape == (rows, sum(widths))
    torch.testing.assert_close(out, want, rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize("rows", [3, 12, 255])
def test_decode_batch_keeps_the_tile_kernels(monkeypatch, rows):
    calls, _, _ = _apply_merged(monkeypatch, True, [(256, 6), (128, 6)], rows)
    assert [c[0] for c in calls] == ["multi"]


@pytest.mark.parametrize(
    "shards",
    [
        [(256, 6), (256, 5)],  # mixed bitrates
        [(256, 6), (192, 6)],  # off the 128-wide Hadamard blocks
        [(128, 6)] * 5,  # more sources than the kernel takes
        [(256, 6)],
    ],
)
def test_parts_the_merged_kernel_cannot_take_run_separately(monkeypatch, shards):
    _, want, _ = _apply_merged(monkeypatch, False, shards, 6)
    calls, out, _ = _apply_merged(monkeypatch, True, shards, 6)

    assert calls == [("gemm", torch.bfloat16, n) for n, _ in shards]
    assert torch.equal(out, want)


def test_lm_head_trellis_is_reconstructed_to_bf16_weight(monkeypatch):
    in_f, out_f, k = 128, 256, 4
    rows = torch.arange(in_f).unsqueeze(1) % 7
    cols = torch.arange(out_f).unsqueeze(0) % 5
    expected = (rows - cols).T.to(torch.bfloat16)
    calls = []

    def reconstruct_had_slice(w, trellis, suh, svh, K, mcg, mul1, n_offset):
        calls.append((tuple(w.shape), w.dtype, K, mcg, mul1, n_offset))
        w.copy_((rows - cols).to(torch.float16))

    monkeypatch.setitem(
        sys.modules,
        "exllamav3_ext",
        types.SimpleNamespace(reconstruct_had_slice=reconstruct_had_slice),
    )
    method = Exl3LMHeadMethod()
    assert isinstance(method, UnquantizedEmbeddingMethod)
    layer = torch.nn.Module()
    layer.shard_indices = _vocab(0, out_f)
    method.create_weights(layer, in_f, [out_f], in_f, out_f, torch.bfloat16)
    assert layer.weight.numel() == 0  # filled at load, not expected from the ckpt
    _load(layer, None, _shard_tensors(in_f, out_f, k, 1))
    method.process_weights_after_loading(layer)
    assert calls == [((in_f, out_f), torch.float16, k, False, True, 0)]
    assert layer.weight.dtype == torch.bfloat16
    assert layer.weight.shape == (out_f, in_f)
    assert torch.equal(layer.weight, expected)
    assert not hasattr(layer, "trellis")


def _vocab(start, end):
    return types.SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=end)


def test_lm_head_rank_reconstructs_only_its_vocab_rows(monkeypatch):
    # Vocab 384 over TP 2, 192 rows each (+8 padding): rank 1 owns 192..383.
    calls = []

    def reconstruct_had_slice(w, trellis, suh, svh, K, mcg, mul1, n_offset):
        calls.append((tuple(w.shape), tuple(svh.shape), n_offset))
        w.copy_(torch.arange(n_offset, n_offset + w.shape[1]).expand_as(w))

    monkeypatch.setitem(
        sys.modules,
        "exllamav3_ext",
        types.SimpleNamespace(reconstruct_had_slice=reconstruct_had_slice),
    )
    method = Exl3LMHeadMethod()
    layer = torch.nn.Module()
    layer.shard_indices = _vocab(192, 384)
    method.create_weights(layer, 128, [200], 128, 400, torch.bfloat16)
    _load(layer, None, _shard_tensors(128, 384, 4, 1))

    method.process_weights_after_loading(layer)

    assert calls == [((128, 256), (256,), 128)]
    assert layer.weight.shape == (200, 128)
    rows = torch.arange(192, 384, dtype=torch.bfloat16).unsqueeze(1).expand(-1, 128)
    assert torch.equal(layer.weight[:192], rows)
    assert not layer.weight[192:].any()


def test_gemm_custom_op_has_fake_impl_for_torch_compile():
    from torch._subclasses import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(3, 32, dtype=torch.float16)
        trellis, suh, svh = (
            torch.empty(2, 8, 64, dtype=torch.int16),
            torch.empty(32, dtype=torch.float16),
            torch.empty(128, dtype=torch.float16),
        )
        y = torch.ops.vllm.exl3_gemm(x, [trellis] * 2, [suh] * 2, [svh] * 2, 5, [])
    assert y.shape == (3, 256) and y.dtype == torch.float16
