# Rig line: NemoChonk base

Upstream vLLM with Mistral 5 + 1 commit per topic, for 2x RTX 3090 + 2x RTX 4090. The end state is one build for NemoChonk and both qfn quants. The qfn line is `rig/main`.

Plan and numbers: [docs/specs/nemochonk-rig/spec.md](docs/specs/nemochonk-rig/spec.md).

## In this line

| commit subject | upstream | measured |
| --- | --- | --- |
| `[rig] pinned-host all-reduce without P2P` | #69979 | 6 KB sum: 13.0 us on the 3090 pair, 9.0 us on the 4090 pair |
| `[rig] NemoChonk on sm_86 and sm_89` | mistral/Mistral5-NemoChonk-Preview PR #16 by Sifr-Dev | CPU checks only |
| `[rig] NemoChonk: stop the load on an impossible block scale` | none | CPU test |

Tools are in `benchmarks/nemochonk/`.

## Rules

- Gate by what the card can do or by the model, so qfn stays the same. Check with `classes.py`.
- Every kept or dropped change gets a row here.
