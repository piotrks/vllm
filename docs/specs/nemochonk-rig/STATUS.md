# NemoChonk on the rig: state and next steps

As of 2026-12-19 18:00. Start here; where [spec.md](spec.md) or `RIG.md` says "not run yet", this page is newer.
All numbers are measured on this rig unless marked. MR = `~/workspace/model-research`.

Tuning runs in rounds. Before starting one, read the notebook `MR/docs/nemochonk-loop.md`: how a round runs, what each round measured, next bets, lessons.

## Goal (owner)

1. NemoChonk Nano 95B as fast as possible for 4 coding agents: 1 vLLM service, no MPS, load balanced over the 4 cards. Judged by seconds per agent turn at 1, 2 and 4 agents; at least 50 tok/s per agent.
2. Speed first. Then tune effort and temperature for coding and reasoning.
3. End state: this build also runs qfn AutoRound and qfn EXL3 at their live speed, with `rig-mode nemochonk` behind LiteLLM.

Owner's call: going live with NemoChonk, replacing `rig/main` or the live image, every push.

## What works

- Code: fork `main` (since 2026-12-19; before that branch `rig/unified`). Live qfn still runs the image built from `rig/main` (`v0.35.0`).
- Best setup: TP2 x PP2, card order `0,3,1,2` (3090 pair first), layers 22/18, 2 MTP drafts with the 4-bit draft head, 262k context, 5 chats, memory 0.95, batch budget 2112. KV holds 1.74M tokens (~6.6 full chats).

Short turn test, 3k start, 400-token replies, seconds per turn (noise ~0.2 s at 4 agents):

| Agents | 1 | 2 | 4 |
|---|---|---|---|
| NemoChonk, best setup | 3.4 | 4.1 | 5.4-5.5 |
| Live qfn EXL3 | 4.3 | 5.2 | 6.6 |
| NemoChonk on NInfer (fallback) | 2.4 | 3.5 | 5.8 |

## Speed is not solved

On real Terminal-Bench 4.1 tasks NemoChonk needed 55-129 s per turn including tools, qfn 13-17 s (5 tasks, 1 run each, both on Qwen Code). Causes, biggest first (the order is a guess):

| # | Cause | Evidence | State |
|---|---|---|---|
| 1 | Long replies | 1,200-7,000 tokens per turn, qfn 400-1,400 | open; effort `low` not tried |
| 2 | Reading slows the writers | 4 agents: median 95 tok/s each with nobody reading, 62 with someone reading; 5 agents: 47 | open; next round |
| 3 | Last reply read again every turn | 72 of 75 long replies; ~80% of the tokens read in those turns | client, not vLLM; see below |

Cause 3: Qwen Code adds a ~120-token memory block at the end of each prompt and drops it next turn. With it on, 0 of 8 replies were reused; with it off, 12 of 12 (0.26.0 and 0.30.3). Setting: `memory.enableManagedAutoMemory: false`. vLLM does reuse replies: checked with thinking, tool calls, streaming, temperature 0 and 1. What stays is block rounding, up to 704 tokens per turn. In the realistic check with 4 agents: 15.7 s per turn with the block, 13.9 s without (1 pass each, so the size of the gain is open).

Reading speed: one block takes ~15 ms on the 3090 pair and ~7 ms on the 4090 pair per 1,408-token chunk (derived from step times).

## Next steps

1. **Read settings live qfn has and NemoChonk lacks:** `--long-prefill-token-threshold 1024`, `--prefix-match-unit 64`, `--enable-mamba-shared-prefix-checkpoint`. Not run.
   - From the code: reads end on 704-token blocks, so 1024 means 704-token chunks beside writers, against up to 2,112 now. A lone request is not capped. `--long-prefill-token-threshold-adaptive` raises the cap when few chats run.
   - 704 is divisible by 64, so the match unit should be accepted. The boot decides.
   - Test the threshold alone first, then all 3.
   - Baseline is incomplete: 1 pass at 4 agents (13.9 s per turn, slowest agent 59 s, median writing 102 tok/s, lowest 76), none at 2 or 1. No spread measured. So run the setup without the new flags first, label `read-default`.
   - Keep if: the 4-agent turn time drops by more than the spread between passes, 1 and 2 agents are not slower, answers stay right.
2. **Effort `low` against `high`** with Mistral Vibe, the agent of the model card (Terminal-Bench 4.1: 25.8 at effort `max`). The owner wants no Qwen Code for NemoChonk. The runner is written but has never run; it also records whether Vibe's replies are reused.
3. **Temperature**, after effort. Now at the card's values: temperature 1.0, top_p 1.0, min_p 0.005. Judge 2 and 3 by tasks solved and minutes per task.
4. **Both qfn quants on this build** against live: 4.3 / 5.2 / 6.6 s with default sampling; 3.5 / - / 6.2 at temperature 0. Boot log must say "Pinned-host all-reduce is enabled" and show no late compile. Only then replace the live image.
5. **Context splits** 22/18 and 21/19, 5 agents from 100k. `~/.cache/vllm-nemochonk/win12.sh` holds steps 4 and 5; `win12.sh show` prints the commands.
6. **Going live:** `rig-mode nemochonk`, LiteLLM smoke test (chat, tool call, json_schema), hours of stability.

Later ideas: FP8 KV, RAM spill, 8 or 4 bits for the GDP input matmul (1.34 ms per batch on stage 1), less logits gathering (1.01 ms on stage 2), fewer small launches (1.55 ms on stage 1). Stage map: `MR/docs/nemochonk-dataflow.md`.

Dropped after tests: splits 20/20 and 17/23, 4090s first, PP4, 2 servers with MPS.

## How to run a round

Steps: `MR/docs/nemochonk-loop.md`. Runner: `MR/spikes/read_round.sh`, which holds the flags of the best setup; `SHOW=1` prints the commands. It takes live qfn and the GPU lock for the window and restores them at the end.

| Tool in `MR/spikes/` | Job |
|---|---|
| `replay_agents.py` | realistic check: 30k start, reply and input sizes modelled on 156 real turns; rows in `MR/results/replay-agents.jsonl`, by label |
| `stage_traces.py <...> quick` | 1 short trace instead of the 9-stage tour: only a ~4k read joining 3 writers |
| `tune_nemochonk.py` | short turn test of the table above |
| `tb41_vibe.sh <job> 18084 nemochonk <minutes> <task>...` | Terminal-Bench 4.1 with Vibe; `EFFORT`, `TEMPERATURE` |
| `reply_recorder.py` | proxy that shows where the next prompt differs from the reply |
| `live_speed.py <port>` | speed per agent from the server's log |

## Traps

- Cards: GPU 0 and 3 are 3090s, 1 and 2 are 4090s. GPU 3 sits on a USB4 dock and fell off the bus on 2026-12-19; its PSU was swapped. Never power-cycle the dock while Linux runs.
- The Python venv `~/workspace/vllm/.venv` is shared: never install into it. It lacks FlashInfer's compiled sampler, which live uses, so compare with qfn at temperature 0.
- vLLM's capability checks look at card 0 by default, which is a 3090.
- Compiled `.so` files are not in git; `guard.sh` links them into a new worktree.
- The GPU lock is a directory: check it with `test -e`, never `flock`. If a window script dies, run `python3 bench/live.py close` in MR.
- Replies at temperature 0 are not repeatable, so a text difference alone proves nothing.
- Effort levels are `low`, `high` and `max` only. LiteLLM must map `medium` to `high` and `xhigh` to `max`.
- The stopped Terminal-Bench run `tb41-nemochonk-1648*` shows reward 0 because it was cut off. It is not a score.
