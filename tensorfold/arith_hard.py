#!/usr/bin/env python3
"""Hard arithmetic with thinking ON: "a * b + c", 3-digit a and b, 4-digit c. Usage: arith_hard.py BASE MODEL LABEL BUDGET_S [MAX_ITEMS]
Fixed item order; stops starting new items after BUDGET_S seconds. Writes raw/arith_<LABEL>_hard.json (mcnemar.py A B hard)."""
import json, os, random, re, sys, time, urllib.request
BASE, MODEL, LABEL, BUDGET = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], float(sys.argv[4])
MAXN = int(sys.argv[5]) if len(sys.argv) > 5 else 200
rng = random.Random(4242)
res, t0 = [], time.time()
for _ in range(MAXN):
    a, b, c = rng.randint(112, 987), rng.randint(112, 987), rng.randint(1000, 9999)
    if time.time() - t0 > BUDGET: break
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"Compute {a} * {b} + {c}. Reply with only the final number."}],
            "max_tokens": 4000, "temperature": 0, "reasoning_effort": "high"}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.loads(r.read())
    text = j["choices"][0]["message"].get("content") or ""
    nums = re.findall(r"-?\d[\d,]*", text)
    res.append({"want": a * b + c, "text": text[-80:], "ok": bool(nums) and nums[-1].replace(",", "") == str(a * b + c),
                "tokens": j.get("usage", {}).get("completion_tokens")})
json.dump(res, open(os.path.expanduser(f"~/tf-speedrun/raw/arith_{LABEL}_hard.json"), "w"), indent=1)
tok = sum(x["tokens"] or 0 for x in res)
print(f"hard arith {LABEL} thinking=high: {sum(x['ok'] for x in res)}/{len(res)} correct in {time.time() - t0:.0f}s, {tok} tokens, {tok / (time.time() - t0):.0f} tok/s end to end")
