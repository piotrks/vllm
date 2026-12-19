# Rig line: NemoChonk and qfn on one base

`main` of this fork = upstream vLLM `1d65a268ae` (main after `v0.35.0`, has Mistral 5; no release yet) + 1 commit per topic, for 2x RTX 3090 + 2x RTX 4090. The end state is one build for NemoChonk and both qfn quants. `rig/main` (on `v0.35.0`) still serves qfn; its patches are ported here. NemoChonk runs on this base; neither qfn quant has run on it yet.

**Start here: [state and next steps](docs/specs/nemochonk-rig/STATUS.md).** Design: [docs/specs/nemochonk-rig/spec.md](docs/specs/nemochonk-rig/spec.md).

## In this line

| commit subject | upstream | measured |
| --- | --- | --- |
| `[rig] pinned-host all-reduce without P2P` | #69979 | 6 KB sum: 13.0 us on the 3090 pair, 9.0 us on the 4090 pair |
| `[rig] NemoChonk on sm_86 and sm_89` | mistral/Mistral5-NemoChonk-Preview PR #16 by Sifr-Dev | 14 of 14 GPU tests; the full model gives a right answer, 13.52 GiB of weights per card |
| part of `[rig] NemoChonk on sm_86 and sm_89`: stop the load on an impossible block scale | none | CPU test |
| part of `[rig] NemoChonk on sm_86 and sm_89`: compile the sparse attention kernels at boot | none | CPU checks only |
| `[rig] balance async decodes across pipeline batches` | none | CPU tests only; off with `VLLM_PP_BALANCE_DECODES=0` |
| `[rig] NemoChonk: drafts on the last of 2 stages` | #75718 for the in-place residual | CPU build of 4 ranks; on with `--speculative-config` |
| part of `[rig] pinned-host all-reduce without P2P`: pinned-host all-reduce up to 128 KiB | none | not measured against NCCL above 64 KiB; fits 5 agents with 3 drafts |
| `[rig] compile 2 late kernels at boot` | none | CPU import only; next boot log must show no late compile |
| `[rig] 4-bit draft head for an fp32 target head` | none | CPU tests only; on with 2 keys in `--speculative-config` (spec, slice 5) |
| part of `[rig] NemoChonk on sm_86 and sm_89`: sparse attention FP8 path from the rank's own card | none | CPU tests; native against software FP8 is a GPU test, not run yet |
| `[Perf][Core] Let draft replies overtake a pending step output` | none | CPU tests only; off, on with `VLLM_EARLY_DRAFT_REPLY=1` |
| `[Misc] Add serving-timeline skill` | none | tool: per-rank GPU timeline from traces |

Tools are in `benchmarks/nemochonk/`: `boot.sh` starts NemoChonk, `boot_qfn.sh autoround|exl3` starts a qfn quant with the live flags. Both stop before the load if a model file or a compiled part is missing.

`boot_qfn.sh` has not run on a GPU yet. The venv has no FlashInfer kernels, so requests with top-k or top-p use vLLM's own sampler; live uses FlashInfer's. For a fair speed test use temperature 0.

## Ported from `rig/main`

Gains were measured on `v0.35.0`, not on this base. Details: `docs/results/45-qfn-engines.md` in the rig-config repo.

| commit subject on `rig/main` | here | measured on `v0.35.0` |
| --- | --- | --- |
| `[rig] QSA fp8 on mixed GPUs, thin image` | ported; NemoChonk uses the same helper | makes fp8 KV work on 3090 + 4090 |
| `[rig] GPTQ MoE copy-skip` | upstream #68819 | not measured alone |
| `[rig] buffered n-gram table reads` | ported | +24% together with the next 2 |
| `[rig] pinned-host all-reduce without P2P` | in the first table, up to 128 KiB | see above |
| `[rig] QSA kernels: no live compile per batch count` | ported | see above |
| `[rig] balance async decodes across pipeline batches` | in the first table, with a switch | +7.3%; +14.4% with the NVFP4 draft head |
| `[rig] SM8x hyper-connection kernels, local argmax for MTP` | local argmax ported; kernels are upstream | +4.9% |
| `[rig] EXL3 quantization` | ported; the gated shared expert stays on the main stream | `docs/research/exl3-in-vllm.md` in rig-config |
| `[rig] RAM spill: same chunk size on every pipeline stage` | upstream #72056 | fixes a crash with spilled context on TP2 x PP2 |
| `[rig] EXL3 speed loop: replay agents, guard quality` | ported; `IMAGE` and `CHECKOUT` still point to the `v0.35.0` line | tool: `benchmarks/exl3_loop/loop.py` |

No image recipe yet: `docker/Dockerfile.rig-qsa` and `docker/Dockerfile.rig-exl3` overlay the `v0.35.0` image and stay on `rig/main`. EXL3 needs `exllamav3_ext` from exllamav3 `01194eba` + `docker/exllamav3-rig.patch`, built for `8.6;8.9`. The boot scripts use a copy from the live image, in `~/.cache/vllm-nemochonk/build/`.

Ideas already tried on `v0.35.0`: second table of `RIG.md` on `rig/main`.

## Rules

- Gate by what the card can do or by the model, so qfn stays the same. Check with `classes.py`.
- Every kept or dropped change gets a row here.
