#!/usr/bin/env python3
"""Arithmetic accuracy, a sensitive probe for weight damage. Usage: arith.py BASE MODEL LABEL N [none|high]
N items "a * b + c - d" (2-digit a, b; 3-digit c, d), greedy. Writes raw/arith_<LABEL>_<effort>.json, prints accuracy."""
import json, os, random, re, sys, time, urllib.request
BASE, MODEL, LABEL, N = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], int(sys.argv[4])
EFFORT = sys.argv[5] if len(sys.argv) > 5 else "none"
rng = random.Random(77001)
res, t0 = [], time.time()
for _ in range(N):
    a, b, c, d = rng.randint(12, 99), rng.randint(12, 99), rng.randint(100, 999), rng.randint(100, 999)
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"Compute {a} * {b} + {c} - {d}. Reply with only the final number."}],
            "max_tokens": 64 if EFFORT == "none" else 3000, "temperature": 0, "reasoning_effort": EFFORT}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
    nums = re.findall(r"-?\d[\d,]*", text)
    res.append({"want": a * b + c - d, "text": text, "ok": bool(nums) and nums[-1].replace(",", "") == str(a * b + c - d)})
json.dump(res, open(os.path.expanduser(f"~/tf-speedrun/raw/arith_{LABEL}_{EFFORT}.json"), "w"), indent=1)
print(f"arith {LABEL} thinking={EFFORT}: {sum(x['ok'] for x in res)}/{N} correct in {time.time() - t0:.0f}s")
