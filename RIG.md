# Rig line

1 branch holds everything the rig runs: upstream `v0.35.0` + 1 commit per topic. Start every rig task from its tip. 1 image built from it runs both quants, AutoRound and EXL3; the serve mode picks the quant (`docs/restore-qfn-vllm.md` in the rig-config repo).

Build: `docker/Dockerfile.rig-qsa`, then `docker/Dockerfile.rig-exl3` (commands in their headers).

Gains: tok/s at 4 requests on AutoRound, measured when the topic shipped. Details: `docs/results/45-qfn-engines.md` in the rig-config repo.

## In this line

| commit subject | upstream | measured |
| --- | --- | --- |
| `[rig] QSA fp8 on mixed GPUs, thin image` | `fix/qsa-fp8-current-device` | makes fp8 KV work on 3090 + 4090 |
| `[rig] GPTQ MoE copy-skip` | #68819 | not measured alone |
| `[rig] buffered n-gram table reads` | #66464, #66941 | +24% together with the next 2 |
| `[rig] pinned-host all-reduce without P2P` | #69979 | see above |
| `[rig] QSA kernels: no live compile per batch count` | `fix/qsa-warmup-shapes` | see above |
| `[rig] balance async decodes across pipeline batches` | none | +7.3%; +14.4% with the NVFP4 draft head (a launch flag) |
| `[rig] SM8x hyper-connection kernels, local argmax for MTP` | #71906, #72080 | +4.9% |
| `[rig] EXL3 quantization` | none | `docs/research/exl3-in-vllm.md` in rig-config. 2026-12-19 rounds: -5.1% seconds per agent turn, scores identical on 55 documents. Includes the exllamav3 kernel patch |
| `[rig] RAM spill: same chunk size on every pipeline stage` | none | fixes a crash with spilled context on TP2 x PP2 |
| `[rig] EXL3 speed loop: replay agents, guard quality` | none | tool: `benchmarks/exl3_loop/loop.py` |

## Tried, not in this line

Code stays under the `archive/rig/*` tags (some only on the rig machine). Check here before trying an idea again.

| tag | change | result |
| --- | --- | --- |
| `archive/rig/v0.35.0-gdn-topk` | radix top-k (#72427), fused GDN decode in mixed steps (#71075) | open: no clear gain at 3-5 requests, mixed prefill + decode not compared |
| `archive/rig/v0.35.0-dflash2` | DFlash2 drafter across pipeline stages | mixed, not shipped: small edits +9-19%, new code 3-29% slower than MTP at 1-4 requests, less KV room |
| `archive/rig/v0.35.0-pinned-gather` | pinned-host all-gather | noise: 363.9 vs 360.6 tok/s |
| `archive/rig/v0.35.0-draft-head` | `compute_logits_local`, for batch-sharded sampling (#61018) | noise: 365.5 vs 363.9 tok/s |
| none, notes only | async n-gram row read | rejected: step time +8-9% |
| `archive/rig/exl3-loop` | all steps of the EXL3 speed rounds | kept rounds are in the EXL3 commit |
| none, notes only | EXL3: two-way pinned all-reduce, large experts first, 7 other row splits | no gain, see `docs/research/exl3-in-vllm.md` in rig-config |

## Rules

- New work: 1 short branch from this tip. Kept -> fold into its topic commit and update the first table. Dropped -> `archive/` tag and a row in the second table. Then delete the branch.
- A result without a row here counts as not done.
