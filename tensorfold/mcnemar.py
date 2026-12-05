#!/usr/bin/env python3
"""Paired comparison of two arith runs (same items). Usage: mcnemar.py A_LABEL B_LABEL [effort]"""
import json, math, os, sys
e = sys.argv[3] if len(sys.argv) > 3 else "none"
R = os.path.expanduser("~/tf-speedrun/raw/")
A, B = (json.load(open(R + f"arith_{x}_{e}.json")) for x in sys.argv[1:3])
b = sum(x["ok"] and not y["ok"] for x, y in zip(A, B)); c = sum(y["ok"] and not x["ok"] for x, y in zip(A, B))
n = b + c
# exact two-sided binomial (McNemar) p-value
p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
print(f"{sys.argv[1]} {sum(x['ok'] for x in A)}/{len(A)}  {sys.argv[2]} {sum(x['ok'] for x in B)}/{len(B)}  "
      f"only {sys.argv[1]} right {b}, only {sys.argv[2]} right {c}, exact McNemar p = {p:.3f}")
