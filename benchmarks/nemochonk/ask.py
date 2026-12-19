# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ask a running server one question with a known answer, at temperature 0.

Exit 0: the final reply holds the right number and ended by itself. Exit 1: it did not.
"""

import argparse
import json
import re
import sys
import time
import urllib.request

QUESTION = "How many primes are there below 100?"
ANSWER = "25"
MAX_TOKENS = 4096


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="server address, e.g. http://127.0.0.1:18084")
    parser.add_argument("model")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": QUESTION}],
        "reasoning_effort": "low",
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    request = urllib.request.Request(
        f"{args.url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        reply = json.load(response)
    seconds = time.monotonic() - start
    choice = reply["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    thinking = message.get("reasoning") or message.get("reasoning_content") or ""
    tokens = reply["usage"]["completion_tokens"]
    print(f"question:  {QUESTION}")
    print(f"thinking:  {thinking[-500:]!r}")
    print(f"reply:     {text!r}")
    print(f"finish:    {choice['finish_reason']}, {tokens} tokens in {seconds:.1f} s")
    right = ANSWER in re.findall(r"\d+", text) and choice["finish_reason"] == "stop"
    print("answer:    " + ("RIGHT" if right else f"WRONG, expected {ANSWER}"))
    return 0 if right else 1


if __name__ == "__main__":
    sys.exit(main())
