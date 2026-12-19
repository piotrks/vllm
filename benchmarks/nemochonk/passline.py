# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turn the JSON rows of layer.py and allreduce.py into the slice 1 verdict.

Formulas: docs/specs/nemochonk-rig/spec.md, "Pass line". An input that is missing, or
whose numeric check did not pass, counts as not measured and can never give a PASS.
Exit 0: PASS, 1: FAIL, 3: not measured.
"""

import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

TURN_TOKENS, PROMPT_TOKENS, CHUNK_TOKENS = 400, 1300, 512
TOKENS_PER_PASS = 1 + 0.67 + 0.67**2
CHUNK_MS, REST_MS, STAGE_GAP_MS = 75.0, 2.0, 0.06
MOE_PER_STAGE = 14
PROMPT_EXPERT_US = 2600
DENSE_COUNT = {
    "shared_w1": 28,
    "shared_w2": 28,
    "ffn_w1": 4,
    "ffn_w2": 4,
    "gdp_gate": 32,
    "gdp_out": 32,
}
# The 8 attention mixers are not timed: 5.19 GB without the head against 4.96 GB timed.
DENSE_UNTIMED = 5.19 / 4.96
ROUTED_BYTES, DENSE_BYTES = 1536, 6144
ROUTED_SUMS, DENSE_SUMS = 28, 72
SEPARATE_LIMIT_US, MERGED_LIMIT_US = 49, 67
SAME_PAIRS = ((0, 3), (1, 2))
C3090, C4090 = "RTX 3090", "RTX 4090"


class Target(NamedTuple):
    agents: int
    name: str
    seconds: float
    rows: int
    required: bool


TARGETS = (
    Target(4, "NInfer 5.7 s", 5.7, 6, True),
    Target(1, "qfn 4.0 s", 4.0, 3, True),
    Target(2, "NInfer 3.5 s", 3.5, 3, False),
    Target(1, "NInfer 2.4 s", 2.4, 3, False),
)


class Results:
    def __init__(self, path: Path) -> None:
        self.ok: dict[tuple, bool] = {}
        self.expert: dict[tuple, float] = {}
        self.dense: dict[tuple, float] = {}
        self.sums: dict[tuple, dict[str, float]] = {}
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"skipped a broken line: {line[:60]}")
                continue
            card = row.get("card", "")[-len(C3090) :]
            if row["kind"] == "check":
                self.ok[card, row["kernel"], row["arm"]] = row["ok"]
            elif row["kind"] == "expert":
                key = card, row["kernel"], row["arm"], row["rows"]
                self.expert[key] = row["us"]
            elif row["kind"] == "dense":
                key = card, row["kernel"], row["name"], row["arm"], row["rows"]
                self.dense[key] = row["us"]
            elif row["kind"] == "sum" and row["ok"]:
                key = tuple(row["gpus"]), row["bytes"]
                self.sums.setdefault(key, {})[row["method"]] = row["us"]

    def best_expert(self, card: str, arm: str, rows: int) -> tuple[float, str] | None:
        times = [
            (us, kernel)
            for (c, kernel, a, m), us in self.expert.items()
            if (c, a, m) == (card, arm, rows) and self.ok.get((card, kernel, arm))
        ]
        return min(times, default=None)

    def dense_ms(self, card: str, arm: str, rows: int) -> float | None:
        """Dense time of half the model's blocks, without the head."""
        total = 0.0
        for name, count in DENSE_COUNT.items():
            kernel = "bf16" if name.startswith("gdp") else "mxfp8"
            us = self.dense.get((card, kernel, name, arm, rows))
            checked = kernel == "bf16" or all(
                self.ok.get((card, "dense", f"shared_{w}")) for w in ("w1", "w2")
            )
            if us is None or not checked:
                return None
            total += count / 2 * us
        return total * DENSE_UNTIMED / 1000

    def sum_us(self, pair: tuple[int, int], size: int) -> float | None:
        return min(self.sums.get((pair, size), {}).values(), default=None)

    def stage_sums_ms(
        self, pair: tuple[int, int], rows: int, merged: bool = False
    ) -> float | None:
        """Time of the sums in half the model's blocks."""
        small = ROUTED_BYTES + DENSE_BYTES if merged else ROUTED_BYTES
        large_count = DENSE_SUMS - ROUTED_SUMS if merged else DENSE_SUMS
        first = self.sum_us(pair, rows * small)
        second = self.sum_us(pair, rows * DENSE_BYTES)
        if first is None or second is None:
            return None
        return (ROUTED_SUMS * first + large_count * second) / 2 / 1000


def show(value: float | None, unit: str = "ms") -> str:
    return "not measured" if value is None else f"{value:.2f} {unit}"


def stage_budget_ms(target: Target) -> float:
    chunks = math.ceil(target.agents * PROMPT_TOKENS / CHUNK_TOKENS)
    writing = target.seconds * 1000 - chunks * CHUNK_MS
    return writing / (TURN_TOKENS / TOKENS_PER_PASS) / 2 - STAGE_GAP_MS


def judge(results: Results, target: Target) -> str:
    dense = results.dense_ms(C3090, "half", target.rows)
    sums = results.stage_sums_ms(SAME_PAIRS[0], target.rows)
    best = results.best_expert(C3090, "half", target.rows)
    parts = {"dense": dense, "sums": sums, "experts": best}
    missing = [name for name, value in parts.items() if value is None]
    budget = None
    if dense is not None and sums is not None:
        spare = stage_budget_ms(target) - dense - sums - REST_MS
        budget = spare / MOE_PER_STAGE * 1000
    if missing:
        verdict = f"not measured ({', '.join(missing)})"
    else:
        verdict = "PASS" if best[0] <= budget else "FAIL"
    measured = "not measured" if best is None else f"{best[0]:.0f} us ({best[1]})"
    print(
        f"{target.agents} agent(s), {target.name}, {target.rows} rows: "
        f"stage {stage_budget_ms(target):.2f} ms, dense {show(dense)}, "
        f"sums {show(sums)}, rest {REST_MS} ms (guess) -> "
        f"expert budget {'not measured' if budget is None else f'{budget:.0f} us'}, "
        f"measured {measured}: {verdict}{'' if target.required else ' (goal only)'}"
    )
    return verdict.split(" (")[0]


def net_line(results: Results, rows: int) -> str:
    """TP2 x PP2 against PP4: time saved on each stage minus its sums."""
    total = {False: 0.0, True: 0.0}
    for card, pair in zip((C3090, C4090), SAME_PAIRS):
        experts = [results.best_expert(card, arm, rows) for arm in ("whole", "half")]
        dense = [results.dense_ms(card, arm, rows) for arm in ("whole", "half")]
        if None in experts or None in dense:
            return f"{rows} rows: net not measured ({card} experts or dense)"
        saved = MOE_PER_STAGE * (experts[0][0] - experts[1][0]) / 1000
        saved += dense[0] - dense[1]
        for merged in total:
            sums = results.stage_sums_ms(pair, rows, merged)
            if sums is None:
                return f"{rows} rows: net not measured (sums on GPUs {pair})"
            total[merged] += saved - sums
    return (
        f"{rows} rows: TP2 x PP2 saves {total[False]:+.2f} ms net per pass "
        f"against PP4, {total[True]:+.2f} ms with merged sums (head not counted)"
    )


def layout(results: Results) -> str:
    times = [results.sum_us(pair, DENSE_BYTES) for pair in SAME_PAIRS]
    detail = ", ".join(
        f"GPUs {a}+{b} {show(us, 'us')}" for (a, b), us in zip(SAME_PAIRS, times)
    )
    if None in times:
        return f"not measured (6 KB sum: {detail})"
    slowest = max(times)
    if slowest <= SEPARATE_LIMIT_US:
        name = "TP2 x PP2"
    elif slowest <= MERGED_LIMIT_US:
        name = "TP2 x PP2 with merged sums"
    else:
        name = "PP4"
    return f"{name} (6 KB sum: {detail})"


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(f"{__doc__}\nusage: passline.py <results.jsonl>")
        return 0 if sys.argv[1:] in (["-h"], ["--help"]) else 64
    results = Results(Path(sys.argv[1]))
    for (card, kernel, arm), ok in results.ok.items():
        if not ok:
            print(f"numbers WRONG, timing ignored: {card} {kernel} {arm}")
    required = [judge(results, t) for t in TARGETS if t.required]
    for target in TARGETS:
        if not target.required:
            judge(results, target)
    prompt = results.best_expert(C3090, "half", CHUNK_TOKENS)
    if prompt is None:
        print("512-row expert call: not measured")
    else:
        word = "within" if prompt[0] <= PROMPT_EXPERT_US else "ABOVE"
        print(
            f"512-row expert call: {prompt[0]:.0f} us ({prompt[1]}), "
            f"{word} {PROMPT_EXPERT_US} us (guess)"
        )
    for rows in sorted({key[3] for key in results.expert} - {CHUNK_TOKENS}) or [3]:
        print(net_line(results, rows))
    print(f"build first: {layout(results)}")
    if "FAIL" in required:
        verdict, code = "FAIL", 1
    elif "not measured" in required:
        verdict, code = "not measured", 3
    else:
        verdict, code = "PASS", 0
    print(f"verdict: {verdict}")
    return code


if __name__ == "__main__":
    sys.exit(main())
