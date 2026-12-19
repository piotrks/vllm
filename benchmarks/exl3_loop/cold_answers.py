# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""SPIKE: does a long prompt get the right answer with and without cached prefix?

  cold_answers.py OUT.jsonl [REPEATS]

Same greedy question each time on the test server; prints how each answer ended.
"""

import json
import sys
import time
import urllib.request
from collections import Counter

URL = "http://localhost:8098/v1/chat/completions"
CODE = "84213"
FILLER = "\n".join(
    f"Record {i}: shelf {i * 7 % 97} holds {i * 13 % 89} boxes." for i in range(260)
)
QUESTION = (
    f"{FILLER}\nThe secret code is {CODE}.\n{FILLER}\n"
    "What is the secret code? Answer with the number only."
)


def ask(salt):
    body = {"model": "qfn", "messages": [{"role": "user", "content": QUESTION}]}
    body |= {"max_tokens": 3000, "temperature": 0, "cache_salt": salt}
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    reply = json.load(urllib.request.urlopen(req, timeout=120))
    choice, usage = reply["choices"][0], reply["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "right": CODE in (choice["message"]["content"] or ""),
        "finish": choice["finish_reason"],
        "out": usage["completion_tokens"],
        "cached": cached,
        "message": choice["message"],
    }


def main():
    out, repeats = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    run = str(time.time())
    ask(f"{run}-shared")
    with open(out, "a") as f:
        for kind in ("cold", "cached"):
            ended = Counter()
            for i in range(repeats):
                row = ask(f"{run}-{i}" if kind == "cold" else f"{run}-shared")
                f.write(json.dumps({"kind": kind} | row) + "\n")
                ended[row["right"], row["finish"], row["out"], row["cached"]] += 1
            for (right, finish, tokens, cached), n in ended.most_common():
                print(
                    f"{kind}: {n}x right={right} finish={finish} "
                    f"out={tokens} cached={cached}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
