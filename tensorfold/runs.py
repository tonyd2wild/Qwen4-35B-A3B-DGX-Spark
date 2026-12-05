"""Per-run means of a multi-run suite file: first pass vs repeats. Usage: runs.py LABEL [mode]"""
import json, os, sys, statistics
mode = sys.argv[2] if len(sys.argv) > 2 else "greedy"
d = json.load(open(os.path.expanduser(f"~/tf-speedrun/raw/suite_{sys.argv[1]}_{mode}.json")))["prompts"]
n = len(next(iter(d.values()))["runs"])
for i in range(n):
    rs = [v["runs"][i] for v in d.values() if v["runs"][i].get("decode_tok_s")]
    tok = sum(r["completion_tokens"] - 1 for r in rs); sec = sum((r["completion_tokens"] - 1) / r["decode_tok_s"] for r in rs)
    by = {}
    for v in d.values():
        r = v["runs"][i]
        if r.get("decode_tok_s"): by.setdefault(v["type"], []).append(r["decode_tok_s"])
    print(f"run {i}: mean {statistics.mean(r['decode_tok_s'] for r in rs):.2f} wtd {tok / sec:.2f} | " +
          " ".join(f"{t[:5]} {statistics.mean(x):.1f}" for t, x in by.items()) + f" | pass {sum(bool(v['runs'][i].get('pass')) for v in d.values())}/{len(d)}")
