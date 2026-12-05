#!/usr/bin/env python3
"""Greedy agreement of a candidate suite run vs a reference run. Usage: compare.py REF.json CAND.json
Per prompt: identical?, common-prefix share of words, difflib word ratio. Agreement = mean word ratio."""
import json, sys, difflib, statistics
ref, cand = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
rows, ratios, ident = [], [], 0
for pid, rv in ref["prompts"].items():
    if pid not in cand["prompts"]:
        continue
    a = (rv["runs"][0].get("content") or "") + json.dumps(rv["runs"][0].get("tool_calls") or [])
    for run in cand["prompts"][pid]["runs"]:
        b = (run.get("content") or "") + json.dumps(run.get("tool_calls") or [])
        wa, wb = a.split(), b.split()
        pre = 0
        for x, y in zip(wa, wb):
            if x != y: break
            pre += 1
        ratio = difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()
        same = a == b
        ident += same; ratios.append(ratio)
        rows.append((pid, same, round(pre / max(1, len(wa)), 3), round(ratio, 3)))
for r in rows:
    print(f"{r[0]:16s} identical={r[1]!s:5s} prefix={r[2]:.3f} ratio={r[3]:.3f}")
print(f"IDENTICAL {ident}/{len(rows)}  mean word agreement {statistics.mean(ratios):.4f}  min {min(ratios):.3f}")
