# NemoChonk on the 4-card rig

Goal: run NemoChonk Nano 95B as one vLLM service on 2x RTX 3090 + 2x RTX 4090, faster per agent turn than today's servers with 1, 2 and 4 coding agents.

State and next steps: [STATUS.md](STATUS.md).

Labels: **read** = read in code, **calc** = calculated from shapes, **measured**, **guess**. Paths are relative to this worktree; `M` = `vllm/models/mistral/mistral5/nvidia`.

## Fixed decisions

- Weights: Mistral's release unchanged (MXFP4 experts, MXFP8 dense, BF16 rest). Build for no other format.
- Experts: Humming, set with `--moe-backend humming`; Marlin stays selectable. BF16 activations.
- Dense: Marlin MXFP8 weights with BF16 activations. The release was trained at MXFP8 (model README, line 408) and `qscale_weight` holds the scales for it, so the 2.7% rounding below is intended.
- One service, no MPS. Layout: TP2 x PP2, stage 0 = GPUs 0+3 (3090s), stage 1 = GPUs 1+2 (4090s), PCI bus order, 20 blocks each.
- End state: one build that also runs qfn AutoRound and qfn EXL3. So gate NemoChonk behaviour by model or quant, never by card alone, and take shared topics from `rig/main` unchanged.
- Fallback if the 3090 misses the pass line: EXL3. That is the coordinator's call; don't start it.

## Slice 1: the killing test

Question: do the experts and the dense MXFP8 path give right numbers, fast enough, on one 3090, and what does a 2-card sum cost?

### Intent cases

```
+1 Real expert weights on a 3090 -> the same output as a plain decode of the release
   Verify (concept): each row differs from the reference by less than 1%, for both kernels
   Check: layer.py --check prints "experts marlin|humming: OK max_rel_err=<x>" for 1, 2, 4 and 512 rows
+2 Real dense MXFP8 weights on a 3090 -> exactly the loader's MXFP8 values are used
   Verify (concept): reading the weights back through the kernel returns the values the loader makes (FP8 x scale), bit for bit
   Check: layer.py --check prints "dense w1|w2: OK identical"
+3 4 agents at work -> the timings say whether a turn can take 5.7 s or less
   Verify (concept): one line names the fastest kernel, its time per layer and pass or fail
   Check: passline.py <results.jsonl> prints budget, measured time, PASS|FAIL per agent count
+4 Two cards share a layer -> we know if that beats whole layers per card
   Verify (concept): time saved minus time spent on sums, for 3 and 6 rows (1, 2 and 4 with --full)
   Check: passline.py prints net ms per pass and the layout to build first
-1 One block scale is wrong -> the check must NOT pass
   Verify (concept): a factor 2 on one expert is reported as an error
   Check: layer.py --check --corrupt-scale exits 2 (adds 1 to every scale byte of 1 expert); 1 means the error was missed or an arm crashed
-2 One kernel crashes on sm_86 -> the other results must NOT be lost
   Verify (concept): the remaining arms still report
   Check: layer.py --fail-arm marlin still writes the humming rows and exits non-zero
-3 The sum over two cards is wrong or on the wrong cards -> its timing must NOT count
   Verify (concept): each result is compared bit for bit and names both cards
   Check: allreduce.py exits non-zero on a mismatch or an unexpected card name
```

### Result (1 run, 2026-12-19)

**Measured**, `~/.cache/vllm-nemochonk/results.jsonl`, `run.sh`, n=1:

| What | Humming | Marlin |
|---|---:|---:|
| 3090 expert layer `half`, 3 rows | 87 us | 100 us |
| 3090 expert layer `half`, 6 rows | 160 us | 171 us |
| 3090 expert layer `half`, 512 rows | 1614 us | 2179 us |

- Numbers: both kernels right on both card types, largest error 0.42%. Dense reads back identical. Both kernels catch the corrupted scale.
- Per 3090 stage: dense 2.04 ms, sums 0.95 ms (3 rows) and 1.36 ms (6 rows). 6 KB pinned sum: 13.0 us on GPUs 0+3, 9.0 us on 1+2.
- Expert time allowed with these inputs ("rest" is still the 2.0 ms guess): 4 agents 532 us PASS; 2 agents 217 us PASS; 1 agent at 4.0 s 354 us PASS; 1 agent at 2.4 s 52 us FAIL (goal only).
- TP2 x PP2 saves 3.33 ms (3 rows) and 4.27 ms (6 rows) per pass against PP4, so it is the layout. Merged sums would add ~0.27 ms.

On CPU: reference decode, scale maths, `-1` against the reference itself, `passline.py` on made-up rows, imports. The rest needs the GPU window.

### Files

New, in `benchmarks/nemochonk/`:

| File | Job |
|---|---|
| `layer.py` | check and time the kernels on 1 card, append JSON rows |
| `allreduce.py` | check and time the sums on 1 pair, append JSON rows |
| `passline.py` | turn the rows into the verdict (formula below) |
| `run.sh` | run all of it, continue after a failed arm, exit non-zero if any failed |

Slice 1 changes no file under `vllm/`.

### Shapes

72 sublayers in 40 blocks: 32 GDP (recurrent) + 8 sparse MQA mixers, 28 MoE + 4 dense FFN. **Calc** sizes:

| Part | Count | Whole weight, N x K | Format | Bytes per layer |
|---|---:|---|---|---:|
| Expert w1, w2 | 28 x 512 | 4096 x 768, 768 x 4096 | MXFP4 | 3.34 MB per expert, 1.71 GB per layer |
| GDP `wqkv_gate` | 32 | 18432 x 3072 | BF16 | 113 MB |
| GDP `o_proj` | 32 | 3072 x 1536 | BF16 | 9.4 MB |
| Shared expert w1, w2 | 28 | 4096 x 3072, 3072 x 4096 | MXFP8 | 26 MB |
| Dense FFN w1, w2 | 4 | 12288 x 3072, 3072 x 12288 | MXFP8 | 78 MB |
| Head | 1 | 262144 x 3072 | BF16 | 1.61 GB |

Dense total per pass: 6.80 GB, halved by TP2. Gate, down and up projections (0.35 GB) are replicated.

Expert math: top-10 of 512; `y = sum(weight * w2(act(w1(x))))`, `act(x) = relu(16 * tanh(x / 16))^2`, no gate branch, no bias.

Split for TP2: w1 and BF16/MXFP8 column layers halve N; w2 and `o_proj` halve K.

### Arms

Rows: 3 and 6 (1 and 2 agents with 2 drafts each) and 512 by default; 1, 2, 4 with `--full`. Run on one 3090 and one 4090.

- **Experts:** Marlin and Humming, each with
  - `whole`: hidden 4096, 512 experts (PP4)
  - `half`: hidden 2048, 512 experts (TP2 by width)
  - `ep`: hidden 4096, 256 local experts through `expert_map` (TP2 by expert). Cost = the slower rank. **Calc:** with uniform routes that rank gets 6.2 of 10 routes at 1 row. Real routing is skewed, so treat this arm as a hint. `--full` only.
- **Dense MXFP8:** Marlin FP8 weights with BF16 activations, against BF16 weights (`--full` only). BF16 costs +1.18 GB over the whole model (**calc**). Whole and half. The 8 mixers are not timed; `passline.py` adds 5% for them.
- **BF16:** `wqkv_gate`, `o_proj`, head. Whole and half.

Timing: replay a CUDA graph between CUDA events after warm-up, like `time_graph` (`benchmarks/kernels/benchmark_mxfp8_tp4.py:56`). Put several route sets in one graph, so the weights are not already in the card's cache. Print peak memory per arm.

### Weights and reference

- Real sample: `~/.cache/vllm-nemochonk/real/sample.bin` + `sample.json` (layer 12, experts 0-3 and the shared expert; `at`, `len`, `shape`, `dtype` per tensor). `fetch_sample.py` next to it shows how it was fetched.
- Tile the 4 experts to 512 and roll the w1 rows by a different amount per expert. A wrong route then changes the output.
- Reference: decode the weights exactly, round to BF16 after w1, after the tanh clamp, after the square and per route, sum in float32. The low nibble is the first column. **Measured** on CPU: this rounding alone moves a row by up to 0.54% against plain float32 (512 rows, `half`), so the 1% tolerance (**guess**) leaves about a factor 2.
- Dense check: feed an identity matrix in chunks; the output must equal the decoded FP8 weights.

### Block scales

- Release: one scale per 1x32 block along the input. Experts: `weight` U8 `[N, K/2]`, `weight_scale` U8 `[N, K/32]`, value `2^(byte - 127)`. Dense: BF16 `weight` + F32 `qscale_weight` `[N, K/32]`; the loader turns them into FP8 + a scale byte. The released dense `weight` is not rounded to FP8 yet: **measured** on layer 12, the loader's rounding changes it by 2.7% (relative norm). That is intended, see Fixed decisions.
- Marlin shifts the scale byte into the BF16 exponent (`csrc/quantization/marlin/dequant.h:507`, **read**): exact for bytes 1-254, byte 0 becomes 0.
- **Measured** on the sample: all 112 dense `qscale_weight` tensors of the release are exact powers of two, exponent bytes 56-121. **Measured** on the full release (coordinator): all 29,696 expert scale tensors have bytes 61-126, none is 0 or 255. The loader stops on 0 or 255 (`check_scale_bytes`, `M/model.py`).
- Humming takes bytes and weights as they are (`Mxfp4WeightSchema`, group size 32, **read**).

### Calling the kernels

Marlin experts (`quantization/...` = `vllm/model_executor/layers/quantization/...`):

- Prepare: `prepare_moe_mxfp4_layer_for_marlin(layer, w1, w2, w1_scale, w2_scale, None, None)`, `quantization/utils/marlin_utils_fp4.py:403`. Inputs have a leading expert dimension. `layer` only needs `params_dtype`. Returns 6 values.
- Run: `fused_marlin_moe`, `vllm/model_executor/layers/fused_moe/experts/marlin_moe.py:206`, with `quant_type_id=scalar_types.float4_e2m1f.id`, `activation=MoEActivation.CLAMPED_RELU2_NO_MUL`, `activation_config=ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0)`, float32 `topk_weights`, and for `ep` `global_num_experts=512` + `expert_map`.

Humming experts:

- Follow `_make_humming_experts`, `tests/kernels/moe/test_moe.py:1762`, with `make_dummy_moe_config`, `tests/kernels/moe/utils.py:67`.
- Differences: prepare with `HummingExpertsBase.prepare_mxfp4_weights(layer, ..., activation_key=None)` (`vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py:183`); set `layer.layer_name`; the config must carry `activation_clamped_relu2_limit=16.0`.
- Class: `HummingIndexedExperts` (line 834). For `ep` also time `HummingGroupedExperts` (line 1058), which vLLM picks with expert parallelism.
- Buffers: `workspace_shapes(...)` counts BF16 elements, then `apply(...)` (line 949).
- `apply` reads the forward context. Outside a model, wrap it in `override_forward_context(SimpleNamespace(dp_metadata=None))` (`vllm/forward_context.py`).
- Needs a CUDA device even to build. The first call compiles; keep that out of the timing.

Dense MXFP8: `prepare_mxfp8_layer_for_marlin` and `apply_mxfp8_marlin_linear`, `quantization/utils/marlin_utils_fp8.py:402` and `:358`. The layer needs `weight`, `weight_scale`, `input_size_per_partition`, `output_size_per_partition`; set the default dtype to BF16 first. vLLM already allows this path from sm_75 up (`vllm/model_executor/kernels/linear/mxfp8/marlin.py`).

Environment traps:

- Interpreter: `/home/piotrks/workspace/vllm/.venv/bin/python` (3.14, no pip). Slice 1 scripts add the compiled kernels with:
  ```python
  sys.path[:0] = ["/home/piotrks/workspace/vllm-nemochonk", os.path.expanduser("~/.cache/vllm-nemochonk/site")]
  import vllm
  vllm.__path__.append("/home/piotrks/workspace/vllm/vllm")
  ```
- The `site` folder holds Humming 0.1.21.post1, the version this base wants; the venv has 0.1.20.
- With this set-up the Marlin, Humming and pinned all-reduce modules import on CPU (**measured**). Whether the older compiled kernels match this base on a GPU shows in the numeric check.
- That set-up cannot import `M/model.py`: the worktree's own `vllm_flash_attn` folder hides the compiled one. So `layer.py` repeats the loader's MXFP8 maths.
- From slice 2 on: git-ignored links from the worktree to the `.abi3.so` files of `~/workspace/vllm` and, with priority, of `~/.cache/vllm-nemochonk/build/`, made by `link_compiled_kernels` in `guard.sh`. `guard.sh` also sets the `PYTHONPATH` for every process and stops the boot when a part does not load.

### Two-card sums

Count per pass over the whole model (**read**): 32 GDP `o_proj` + 8 MQA `o_proj` + 28 routed + 28 shared + 4 dense = **100**. The embedding probably adds 1 (unchecked). The fused residual sum is off on these cards.

**72 is possible:** send a block's routed output (768 per row) and shared output (3072 per row) as one message. Both exist before either is used (`M/moe.py:298` and `:303`); the routed norm and up projection then move after the sum.

| Rows | 1 | 2 | 4 | 3 | 6 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| Routed, KB | 1.5 | 3 | 6 | 4.5 | 9 | 768 |
| Dense or mixer, KB | 6 | 12 | 24 | 18 | 36 | 3072 |
| Merged, KB | 7.5 | 15 | 30 | 22.5 | 45 | 3840 |

- By default time the sizes for 3 and 6 rows plus 6 KB; every size above with `--full`. Use plain NCCL (`PyNcclCommunicator`) and, up to 64 KiB, `PinnedHostAllReduce` (`vllm/distributed/device_communicators/pinned_host_all_reduce.py`, commit `05c17845ae`, same code as `rig/main`).
- Pattern: `benchmark_allreduce_single`, `benchmarks/kernels/benchmark_device_communicators.py:405`.
- Pairs: 0+3 (3090s), 1+2 (4090s), 0+1 (mixed), with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
- `vllm/_pinned_host_ar_C.abi3.so` is git-ignored, copied from image `vllm-rig:v0.35.0-exl3-tiles` to `~/.cache/vllm-nemochonk/build/`.

### Pass line

Turn = read ~1.3k tokens per agent in 512-token chunks + write 400 tokens.

```
tokens_per_pass = 1 without drafts, 1 + 0.67 + 0.67^2 = 2.12 with 2 drafts
stage_budget    = (turn - chunks * chunk_time) / (400 / tokens_per_pass) / 2 - 0.06 ms
expert_budget   = (stage_budget - dense - 50 sums - rest) / 14 MoE layers
```

Two stages, so 4 agents run as 2 batches of 2. Inputs until measured: dense 1.73 ms (1.30 GB at 80% of 936 GB/s), sums 50 x 27 us = 1.35 ms, rest 2.0 ms (**guess**: norms, recurrent update, scheduler), chunk 75 ms (**guess**). Fixed part: 5.08 ms. Draft acceptance 0.67 was measured on NInfer.

Expert time allowed per layer on the 3090, arm `half` (**calc**):

| Agents | Target | Rows with 2 drafts | Stage budget | Per MoE layer | Weight reads alone |
|---:|---|---:|---:|---:|---:|
| 4 | NInfer 5.7 s | 6 | 12.85 ms | **555 us** | 107 us |
| 2 | NInfer 3.5 s | 3 | 8.02 ms | **210 us** | 54 us |
| 1 | qfn 4.0 s | 3 | 9.94 ms | **347 us** | 54 us |
| 1 | NInfer 2.4 s | 3 | 5.70 ms | 44 us | 54 us |

- **Pass:** on the 3090 the faster kernel stays within 555 us at 6 rows and 347 us at 3 rows, with numbers right. 210 us at 3 rows is the goal for 2 agents.
- The 2.4 s target with 1 agent is out of reach in this model: reading the weights alone takes longer than the budget. It needs a smaller "rest" than guessed.
- Without drafts, 4 agents in 5.7 s leave 68 us at 2 rows, so drafts are needed. The floor of 50 tok/s per agent leaves 347 us at 2 rows.
- Reading: a 512-row expert call within ~2.6 ms per layer on the 3090 (**guess**: 75 ms minus ~38 ms for large sums, dense and rest, over 14 layers).
- `passline.py` replaces dense, sums and expert times with the measured ones and keeps the rest as named constants.

### TP2 x PP2 or PP4

TP2 halves dense and expert time and pays for the sums (**calc**, whole model, 80% of memory speed for dense):

| Rows | Saved per pass | Net at 27 us per sum | Break-even, 100 sums | Break-even, 72 sums |
|---:|---:|---:|---:|---:|
| 1 | 4.85 ms | +2.15 ms | 49 us | 67 us |
| 2 | 5.33 ms | +2.63 ms | 53 us | 74 us |
| 4 | 6.30 ms | +3.60 ms | 63 us | 87 us |

- PP4: each card owns whole layers, uneven counts, up to 4 batches in flight. No sums, but every batch waits for all 4 stages.
- Writing 400 tokens with 2 drafts, same assumptions: TP2 x PP2 2.4 s (1-2 agents) and 2.7 s (4 agents), PP4 3.0 s for all.
- **Build TP2 x PP2 first** if a 6 KB sum takes 49 us or less on both pairs. 27 us was measured on this rig with qfn. Between 49 and 67 us: TP2 x PP2 with merged sums. Above: PP4.

### GPU run

```
benchmarks/nemochonk/run.sh ~/.cache/vllm-nemochonk/results.jsonl
```

- Order: numeric checks; 3090 experts at 3 and 6 rows, both kernels, `half` and `whole`; sums on pairs 1+2, 0+1, 0+3; 512-row experts; dense; 4090; verdict. `whole` stays in the default run because the PP4 comparison needs it.
- `--full` adds `ep`, rows 1, 2 and 4, dense as BF16 and every sum size. Limit 20 min.
- Default target ~3 min, hard limit 8 min (**guess**: 3-5 min). Humming compiles on first use and is the main unknown.
- Only the checks share cards or run at the same time. Timings run one by one.
- Rows reach the file one by one, so a cut run still gives a verdict. A missing input, or one whose numeric check did not pass, prints "not measured" and never PASS. An older results file is renamed, not mixed in.
- Each step has its own timeout. A new `NVRM: Xid` in the kernel log, or a missing card, stops the run. Match `NVRM: Xid`: the network driver also logs "XID".
- Up to ~12 GiB on GPUs 0 and 1 during the checks, ~5 GiB in the timings (**calc**).
- Needs all 4 cards empty; `run.sh` refuses if one has more than 1 GiB in use. The coordinator opens the window, stops and restores the live server on `:8083`.
- GPU 3 (USB4 dock) fell off the bus on 2026-12-19 (Xid 79). So GPU 0 is the 3090 for `layer.py`, and pair 0+3 is the last of the sums.

## Slices

| # | Outcome | Verify |
|---|---|---|
| 1a | Reference, scale check and `passline.py` on CPU (done) | cases -1 (against the reference) and +3 on made-up rows |
| 1b | `layer.py`, `allreduce.py`, `run.sh` (done on CPU) | imports and `--help` on CPU; the rest in the GPU window |
| 1c | GPU window (done, PASS) | `passline.py` prints kernel, layout, PASS or FAIL |
| 2 | Skeleton: full model on the chosen layout, no drafts, answers one request right (done, PASS) | a short answer at temperature 0 is correct; a load with scale byte 0 fails |
| 3 | 4 chats: pinned sums, even batches, merged sums if they pay | seconds per turn at 1, 2, 4 agents, no drafts |
| 4 | Drafts on 2 stages | same replies as without drafts, then seconds per turn |
| 5 | qfn topics from `rig/main` on this base | both qfn quants match their current speed and answers |

The full release is on disk, read-only: `/media/piotrks/d1tb/models/NemoChonk-Nano-95B-A7B-Preview` (59 GiB).

### Slice 2: full model, one right answer

```
+1 The whole model on the 4 cards -> a right answer
   Verify (concept): one short question at temperature 0 gets the right number and the reply ends by itself
   Check: boot.sh exits 0 and prints "answer: RIGHT"
+2 Cards without FP8 hardware -> the same numbers as a plain reference
   Verify (concept): software FP8, cache write, sparse attention and index scores match a float calculation
   Check: test_sm80_sm89_emul.py, test_sm80_mqa_logits.py; parts run on CPU, all of it through test_gpu.sh
-1 A damaged checkpoint -> the model must NOT load
   Verify (concept): a block scale byte of 0 or 255 stops the load and names the tensor
   Check: test_mistral5.py -k scale_bytes
-2 A qfn model -> must NOT change
   Verify (concept): same layer classes, quantization methods and kernels as before the port
   Check: classes.py <qfn AutoRound> in both trees, diff is empty (EXL3 is not on this base yet: slice 5)
-3 Live server still on the cards, or a GPU error -> must NOT start or keep running
   Verify (concept): the script refuses above 1 GiB in use, and stops its own processes on the first Xid
   Check: boot.sh exits 75 with the live server up; exits 1 with a planted Xid line, nothing left running
```

**Port:** PR #16 of mistral/Mistral5-NemoChonk-Preview by Sifr-Dev (Apache-2.0), head `b788075`. lesj0610/vllm #182 changes fewer lines, but its index scoring needs a FlashInfer part that is not released.

What was in the way, and the fix:

| Obstacle | Fix |
|---|---|
| minimum card sm_90 | `quant_config.py`: 80 |
| sparse attention cache uses FP8 hardware, missing on sm_86 | `M/fp8_e4m3fn_emul.py`: FP8 in software |
| index scoring uses DeepGEMM, sm_90 and up | `M/sm80_mqa_logits.py`: a Triton scorer. DeepGEMM stays required from sm_90 up |
| Marlin ranks ahead of Humming | start flag `--moe-backend humming`. The PR's automatic switch is left out |

- Capability checks look at the first card, a 3090, so the 4090s take the software FP8 path too. Correct, maybe slower.
- **Measured** on CPU, all 4 ranks built without memory: 13.34 GiB of weights each, 20 blocks, 14 MoE, 4 sparse attention layers per stage.
- `classes.py` lists classes and kernels of any model without a GPU. Use it for every later port.
- The compiled kernels of `~/workspace/vllm` should do; nothing is built. Confirmed by the first boot.

First GPU window, in this order:

```
benchmarks/nemochonk/test_gpu.sh
benchmarks/nemochonk/boot.sh
```

- `test_gpu.sh`: GPU 0 only, hard limit 4 min.
- `boot.sh`: port 18084 on localhost, by default 32k context, 4 chats, no CUDA graphs, limit 20 min (`--limit <seconds>`). `--then '<command>'` runs a command after the right answer while the server is up, with the same GPU watch. It stops after 4 min without a new log line or memory change. Log in `~/.cache/vllm-nemochonk/logs/`. Extra arguments go to `vllm serve`: `--moe-backend marlin` for the fallback, `--no-enforce-eager` for graphs.

Result (1 boot, 2026-12-19, 32k context, no graphs), **measured**:

| What | Value |
|---|---|
| `test_gpu.sh` | 14 of 14 in 11 s |
| Boot until healthy | ~150 s, of which 19-23 s load; Triton compiles 32 s on one worker |
| Answer | right, 148 tokens in 7.2 s |
| GPU errors | 0 |
| Weights | 13.52 GiB per card |
| KV cache | 1,185,010 tokens, 3.44 GiB per card |

- The 6.23 GiB "Available KV cache memory" in the log is the estimate before warm-up, not the size in use.
- Stage 2 sets the KV size: it keeps 2.9 GiB free for one step, stage 1 only 0.37 GiB and could hold 6.02 GiB. Likely cause (**guess**): the warm-up asks for prompt logprobs, 2048 tokens x 262,144 words x 4 B = 2 GiB. `--max-logprobs 0` should free it; not tried.
- "force killing" at the end of the log is vLLM's stop timeout of 0 s, not a hang.

Baseline run, with graphs and the 131,072 context of the benchmark:

```
benchmarks/nemochonk/boot.sh --limit <seconds> --then '<command>' \
  --no-enforce-eager -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --async-scheduling --enable-prefix-caching --max-model-len 131072
```

- These arguments resolve on CPU: graphs for 1, 2, 4 chats, async scheduling, prefix caching and kernel warm-up on. No boot with them yet.
- Nothing in the port is tied to 32k. The prefill workspace grows with the context: 5 x 131,072 rows of 1 KB = 0.63 GiB per card, against 0.16 GiB at 32k (**calc**).
- Sparse attention picks 1 to 16 splits by the number of tokens in a step, and the index scorer had variants per prompt length. The first is now compiled for all counts at boot, the second has one variant for all lengths. `boot.sh` prints kernels that still compile after the boot.

### Slice 3

- Even batches: `2d48a99bfd` from `rig/main`, logic as it was, plus a switch: on by default, off with `VLLM_PP_BALANCE_DECODES=0`. Not timed on the GPU yet.
- Pinned sums: already here, on with `VLLM_ALLREDUCE_USE_PINNED_HOST=1`. Kernels that need every unit of the card stall next to a spinning NCCL call, so keep NCCL out of decode (**measured** with qfn).
- Merged sums: `reduce_results=True` at `M/moe.py:271`, forward at `:298-304`, and the block at `M/model.py:494-528`.

### Slice 4: drafts (MTP) on 2 stages

```
+1 The server starts with 2 drafts on TP2 x PP2 -> drafts are used
   Verify (concept): boot is healthy, the question is answered right, and the metrics show accepted draft tokens
   Check: boot.sh <draft flags> exits 0; vllm:spec_decode_num_accepted_tokens_total > 0
+2 The same prompts at temperature 0, drafts on and off -> the same replies
   Verify (concept): the reply text is equal; at the first difference, the two top tokens are near-ties
   Check: the same request file against both servers, diff of the replies
-1 The draft proposes wrong tokens -> the reply must NOT change
   Verify (concept): a draft with random weights has ~0 accepted tokens and gives the reply of the run without drafts
   Check: boot.sh <draft flags with "draft_load_config":{"load_format":"dummy"}>, same request file, diff
-2 One stage, or no drafts -> must NOT load a second embedding
   Verify (concept): only the last of several stages builds one, and only when drafts are on
   Check: tests/v1/worker/test_spec_decode_embed_sharing_pp.py
```

Not run on the GPU yet. From code and CPU builds of all 4 ranks:

- Flag: `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`, or `3`. No flag, no drafts.
- The draft runs whole on stage 2 and shares the head and the input embedding. vLLM builds that embedding on the last stage by itself (`build_target_embed_for_drafter`).
- Extra weights on each stage 2 card: 1.60 GiB (embedding 0.75, draft layer 0.85). Stage 1: none.
- `"use_local_argmax_reduction":true` sends only the top token of each half between the 2 cards. Off by default.
- `--max-logprobs 0` drops the prompt logprobs from the KV sizing step (`run_kv_cache_sizing_warmup`): 2,048 x 262,144 x 4 B = 2 GiB of the 2.9 GiB held back on stage 2 (calculated). Requests for logprobs are then refused; nothing here sends any.
- `--enable-logging-iteration-details` logs the batch make-up of each step. Accepted length is logged per interval, not per step.

### Slice 5: cheaper drafts (4-bit draft head)

```
+1 Drafts on, 4-bit draft head on -> each step is faster, and about as many drafts are accepted
   Verify (concept): step time without prompt tokens falls; tokens per pass stay near the 2.0 of the full head
   Check: same load with and without the 2 keys; iters.py on both logs
+2 The switch is on -> only the draft's head is 4-bit, the main model keeps its full head in fp32
   Verify (concept): the main model's head object, weights and dtype are the same as before
   Check: tests/v1/worker/test_spec_decode_embed_sharing_pp.py -k quantized_head
-1 The 4-bit head picks a wrong draft token -> the reply must NOT change
   Verify (concept): the main model rejects it; same replies at temperature 0 as with the full draft head, except near-ties
   Check: the same request file against both servers, diff of the replies (GPU)
-2 The switch is off -> nothing changes
   Verify (concept): the draft uses the main model's own head in fp32
   Check: same test file, -k quantized_head
```

Not run on the GPU yet.

- Flag: `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_lm_head_quantization":"nvfp4","use_local_argmax_reduction":true}'`. The 2 new keys are the switch.
- Why the head: 1 draft reads half the output head on each card, 131,072 x 3,072 x 2 B = 805 MB. At 1,008 GB/s that takes at least 0.80 ms. In 4 bits it is 226 MB, at least 0.22 ms (calculated).
- A lone request pays ~5.7 ms per step for 2 drafts, 10.2 -> 15.9 ms (measured, 1 run each). About 1.5 ms of it per stage is the wider check of 3 tokens instead of 1; ~2.6 ms is the drafting on stage 2 (both derived from the step times).
- Upstream refuses a 4-bit draft head for this model, since the checkpoint asks for fp32 logits. The draft now runs its head in bf16; the main model stays fp32.
- Cost: ~0.21 GiB on each stage 2 card. Coarser bf16 logits can tie, so acceptance can drop a little.

### Slice 5 notes: measured draft cost

Kernel times of 1 decode step on a stage 2 card, from the GPU trace of 1 writing request, 23/17 split, 2 drafts (n=1 step):

| part | time |
| --- | --- |
| check: output head, then gather of 3 rows | 0.86 + 0.50 ms |
| each draft: output head | 0.84-0.85 ms |
| each draft: gather | 0.18 ms |
| each draft: draft layer, sampling, gaps | ~0.3 ms (the rest) |
| both drafts together | ~2.8 ms |

The 4-bit head should take ~0.24 ms (extrapolated from the bytes), and local argmax drops the draft gather. Together ~0.75 ms less per draft, ~1.5 ms per step of ~16 ms for a lone request. Not run yet.

On CPU, both halves of the real head quantize to 226.5 MB each, all values finite.

### Slice 5 notes: reading speed and repeatability

Reading a prompt, from the step times of a lone request (stage times derived from lone and back-to-back chunks):

| split | stage 1 (3090 pair), 1408 tokens | stage 2 (4090 pair) |
| --- | --- | --- |
| 20/20 | ~299 ms | ~134-147 ms |
| 23/17 | ~341 ms | ~126 ms |

- One block takes ~15 ms on the 3090 pair and ~7 ms on the 4090 pair. The 4090 pair has the slower links (x4 and x4, against x8 and x4), so the sums over PCIe are not the main cause. The work on the 3090 cards is. Which kernel: not measured.
- Blocks moved to stage 1 even out drafting but slow down reading.

Replies at temperature 0 are not repeatable on this server. The same 23/17 server gave different texts for the same 3 prompts, before and after the load (n=1 pair). 2 boots without drafts agreed on 1 of 3 prompts. So a text diff between 2 setups proves nothing yet. The check for slice 5 case -1 and slice 4 case +2 needs this first:

1. Same server, 1 prompt, 20 times, 1 output token, `top_logprobs` 20 (`--max-logprobs 20`). Values differ -> reading is not repeatable. Values agree -> repeat with 64 tokens, to test writing.
2. The largest change of a logprob between repeats is the noise.
3. At the first different token: the gap between the top 2 is within the noise -> harmless near-tie. Larger -> real error.

### Kernel list per layer type

To read next to measured kernel times. Calculated from the checkpoint and the code: weights read per card with 2 cards per stage, for 1 token. N = tokens in the step. A step that checks 2 drafts has N = 3; only the experts read more bytes then (up to 3 times), the other matrices are read once per step.

| part | kernels in order | input -> output per card | weights read per card |
| --- | --- | --- | --- |
| residual (all blocks) | read 3 streams + norm, write + read | [N, 9216] -> [N, 3072] | ~0 |
| GDP mixer | input matmul (bf16) | [N, 3072] -> [N, 9216] | 56.6 MB |
| | decay + beta matmul and conv (`gdn_decode_prep`) | [N, 3072] -> [N, 48] | 0.3 MB |
| | state update (`cake_gated_delta_product_mtp`; reading: cuDNN) | state [12, 64, 128] fp32 per request | 0.4 MB state |
| | gated norm, output matmul (bf16), sum | [N, 768] -> [N, 3072] | 4.7 MB |
| sparse attention | q, k, v matmul (fp8) | [N, 3072] -> [N, 2560] | 8.1 MB |
| | indexer q (fp8), indexer k + weights (bf16), key cache write | [N, 3072] -> [N, 512], [N, 132] | 2.4 MB |
| | score the whole context, top 2048 (`SparseAttnIndexer`) | context x 128 | grows with context |
| | index convert, attention over 2048 rows | [N, 8, 256] | ~1 MB cache per token |
| | output matmul (fp8), sum | [N, 2048] -> [N, 3072] | 6.5 MB |
| experts | router (fp32 math), top 10 of 512 | [N, 3072] -> [N, 512] | 3.1 MB |
| | down to 768 (bf16) | [N, 3072] -> [N, 768] | 4.7 MB |
| | Humming experts (4-bit), sum | [N, 768] -> [N, 768] | 16.7 MB for 10 |
| | norm, up to 3072 (bf16) | [N, 768] -> [N, 3072] | 4.7 MB |
| | shared expert, 2 matmuls (fp8), sum | 3072 -> 2048 -> 3072 | 13.0 MB |
| dense | 2 matmuls (fp8), sum | 3072 -> 6144 -> 3072 | 38.9 MB |
| output head | matmul (bf16 in, fp32 out), gather 512 KB per token | [N, 3072] -> [N, 131072] | 805 MB; 4-bit: 226 MB |
| draft layer | 2 norms, input matmul (fp8), then sparse attention + experts | [N, 6144] -> [N, 3072] | 69 MB |

Blocks per stage. Mixer M = GDP, S = sparse attention; then E = experts, D = dense, or nothing.

| split | stage 1 | stage 2 | MB per card, 1 token |
| --- | --- | --- | --- |
| 20/20 | 10 ME, 4 M, 4 SE, 2 MD | 10 ME, 4 M, 4 SE, 2 MD | 1724 / 1724 |
| 23/17 | 11 ME, 5 M, 5 SE, 2 MD | 9 ME, 3 M, 3 SE, 2 MD | 1949 / 1499 |

Stage 2 also reads the 805 MB head once for the check and once per draft. With 2 drafts that is 2.4 GB, more than its 17-20 blocks together.

### Slice 6: FP8 path from the rank's own card

```
+1 The 4090s are listed first -> each card uses the FP8 code it can run, and the server boots
   Verify (concept): the 3090 ranks take software FP8, the 4090 ranks native FP8
   Check: tests/models/mistral/test_sm80_sm89_emul.py -k current_card
-1 All cards are 3090s -> software FP8 everywhere, as before
   Check: same test
-2 The 2 paths read each other's cache -> results must NOT differ
   Verify (concept): same input, equal cache bytes, scores and attention output
   Check: same file, -k native_and_software (needs a 4090)
```

One helper decides: `vllm/v1/attention/ops/native_e4m3.py`.

## Rules for the coder

- Work only in this worktree. `~/workspace/vllm`, `~/rig-config`, `~/workspace/ninfer` are read-only.
- The GPU is off limits until the coordinator opens a window. Ask before any download over 1 GB.
- One commit per topic, subject `[rig] <topic>`, staged by path, ending `Assisted-by: AI`. No push, no GitHub posts.
- Layout and result tables follow `git -C ~/workspace/vllm show rig/main:RIG.md`. This base has its own `RIG.md`.
- Run Python that reads downloaded files with `python -I`.

## Open questions

1. Is "rest" really ~2 ms per stage? The baseline run decides it, and with it the 1-agent result.
2. How skewed is real routing? It decides between `half` and `ep`.
3. Answered: no expert scale byte in the release is 0 or 255 (see Block scales).
