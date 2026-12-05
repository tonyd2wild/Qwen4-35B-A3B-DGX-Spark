#!/usr/bin/env python3
"""Greedy divergence rate of a candidate vs a reference suite run. Usage: diverge.py REF.json CAND.json
Both ran greedy on the same prompts, so until the first differing word the candidate saw exactly the reference's context:
every word before that point is one teacher-forced top-1 agreement, the first differing word is one disagreement.
Agreement = 1 - divergences / (words compared). Words, not tokens, so the rate per token is a little lower still."""
import json, sys
ref, cand = json.load(open(sys.argv[1]))["prompts"], json.load(open(sys.argv[2]))["prompts"]
agree = div = 0
for pid, rv in ref.items():
    if pid not in cand: continue
    a = ((rv["runs"][0].get("content") or "") + json.dumps(rv["runs"][0].get("tool_calls") or [])).split()
    b = ((cand[pid]["runs"][0].get("content") or "") + json.dumps(cand[pid]["runs"][0].get("tool_calls") or [])).split()
    pre = 0
    for x, y in zip(a, b):
        if x != y: break
        pre += 1
    same = a == b
    agree += pre; div += 0 if same else 1
    print(f"{pid:16s} {'identical' if same else 'diverges at word ' + str(pre + 1):24s} of {len(a)}")
print(f"words agreed before first divergence {agree}, divergences {div}: top-1 agreement {1 - div / (agree + div):.4f}")
