# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPIKE: replay of agents that work at once, the same work on every call.

Each turn resends the whole history, the model's own output and a new tool result,
so most input comes from cache. Sizes and pauses follow 2,689 recorded requests
(rig-config docs/results/40), the same shape as rig-config bench/profile/agent_loop.py.
"""

import http.client
import json
import math
import random
import threading
import time

WORDS = (
    *("river", "mountain", "ledger", "copper", "violet", "engine", "harbor"),
    *("lantern", "quartz", "meadow", "orbit", "falcon", "cedar", "signal"),
    *("marble", "thunder", "velvet", "anchor", "prism", "glacier"),
)
START = 10000  # tokens of system prompt, tools and first task
SHARED = 0.8  # part of START that all agents have in common
MAX_STEP_TOKENS = 3  # 1 token + 2 drafts


def replay(port, salt, agents=4, turns=6, seed=1):
    """Totals over all turns. A new `salt` makes the cache start empty."""

    def post(path, body):
        conn = http.client.HTTPConnection("localhost", port, timeout=300)
        conn.request(
            "POST", path, json.dumps(body), {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]}")
        return resp

    def ids(text):
        body = {"model": "qfn", "prompt": text, "add_special_tokens": False}
        return json.loads(post("/tokenize", body).read())["tokens"]

    def filler(rng, n):
        return ids(" ".join(rng.choice(WORDS) for _ in range(n)) + "\n")[:n]

    def size(rng, median, p90, low, high):
        spread = math.log(p90 / median) / 1.2816
        return min(high, max(low, median * math.exp(rng.gauss(0, spread))))

    def ask(prompt, n, turn):
        body = {"model": "qfn", "prompt": prompt, "max_tokens": n, "ignore_eos": True}
        # Past the end of its answer the model only repeats the end token: no draft is
        # accepted and steps are faster than in real text. min_tokens blocks that token.
        body |= {"min_tokens": n}
        body |= {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "stream": True}
        body |= {"seed": seed * 100 + turn, "return_token_ids": True}
        body |= {"cache_salt": salt, "stream_options": {"include_usage": True}}
        start, first, out, steps, usage = time.time(), None, [], 0, {}
        for line in post("/v1/completions", body):
            if not line.startswith(b"data: {"):
                continue
            data = json.loads(line[6:])
            usage = data.get("usage") or usage
            for choice in data["choices"]:
                new = choice.get("token_ids") or []
                if new:
                    first = first or time.time()
                    steps += math.ceil(len(new) / MAX_STEP_TOKENS)
                    out += new
        if len(out) != n:
            raise RuntimeError(f"{len(out)} tokens instead of {n}")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return out, {
            "wait_s": first - start,
            "decode_s": time.time() - first,
            "steps": steps - 1,  # the first one is inside wait_s
            "out": n,
            "prompt": len(prompt),
            "cached": cached,
        }

    ask_open = ids("<|im_end|>\n<|im_start|>assistant\n<think>\n")
    tool_open = ids("\n</think>\n\n<|im_end|>\n<|im_start|>user\nTool result:\n")
    shared = ids("<|im_start|>user\n")
    shared += filler(random.Random(seed), int(START * SHARED))
    rows, errors, opened = [], [], threading.Barrier(agents)

    def agent(i):
        try:
            rng = random.Random(seed * 1000 + i)
            history = shared + filler(rng, START - len(shared))
            time.sleep(i * 0.7 + rng.random())  # agents never start together
            for turn in range(turns + 1):
                n = int(size(rng, 330, 1700, 40, 3000)) if turn else 64
                out, row = ask(history + ask_open, n, turn)
                rows.append(row)
                if turn == 0:
                    opened.wait(300)
                    time.sleep(i + rng.random())
                tool = filler(rng, int(size(rng, 250, 1500, 20, 8000)))
                history = history + ask_open + out + tool_open + tool
                time.sleep(size(rng, 0.09, 5.3, 0.02, 6))
        except Exception as e:
            errors.append(f"agent {i}: {type(e).__name__} {e}")
            opened.abort()

    start = time.time()
    pool = [threading.Thread(target=agent, args=(i,)) for i in range(agents)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    if errors:
        raise RuntimeError(errors)
    total = {key: sum(row[key] for row in rows) for key in rows[0]}
    return total | {"turns": len(rows), "wall_s": time.time() - start}
