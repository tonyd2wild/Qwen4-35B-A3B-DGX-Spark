#!/usr/bin/env python3
"""Prints the RESULTS.md tables (b) per prompt type, (c) users, ttft ladder, needles from raw/*.json."""
import json, os, statistics
R = os.path.expanduser("~/tf-speedrun/raw/")
def load(n):
    p = R + n
    return json.load(open(p)) if os.path.exists(p) else None

def bytype(s):
    by = {}
    for v in s["prompts"].values():
        by.setdefault(v["type"], []).append(v)
    out = {}
    for t, vs in by.items():
        dec = [x["decode_tok_s"] for x in vs if x["decode_tok_s"]]
        tt = [x["ttft_s"] for x in vs if x["ttft_s"]]
        pf = [x["prompt_tokens"] / x["ttft_s"] for x in vs if x["ttft_s"] and x["prompt_tokens"]]
        tp = [x["tokens_per_round"] for x in vs if x["tokens_per_round"]]
        out[t] = dict(dec=statistics.mean(dec) if dec else None, ttft=statistics.mean(tt), pf=statistics.mean(pf),
                      tpr=statistics.mean(tp) if tp else None, ok=sum(x["pass"] for x in vs), n=len(vs),
                      ptok=statistics.mean([x["prompt_tokens"] for x in vs]))
    return out

f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"
cfgs = [("best TF 262K", "suite_best262k_greedy.json"), ("TF DFlash2 65K (baseline)", "suite_dfl65k_greedy.json"),
        ("TF MTP 65K", "suite_mtp65k_greedy.json"), ("TF plain 65K", "suite_tfplain_greedy.json"), ("vLLM NVFP4 MTP1", "suite_vllm_greedy.json")]
data = {k: bytype(load(v)) for k, v in cfgs if load(v)}
types = ["CODE", "MATH", "PROSE", "STRUCTURED", "NARRATIVE", "JSON", "CHAT", "TOOL"]
print("### Decode tok/s, 1 user, greedy (mean of the type's 2 prompts)\n")
print("| Type | " + " | ".join(data) + " |"); print("|---|" + "---:|" * len(data))
for t in types:
    print(f"| {t} | " + " | ".join(f(data[k][t]["dec"]) for k in data) + " |")
alls = {k: statistics.mean([v["decode_tok_s"] for v in load(dict(cfgs)[k])["prompts"].values() if v["decode_tok_s"]]) for k in data}
print("| **mean** | " + " | ".join(f"**{f(alls[k])}**" for k in data) + " |")
print("\n### TTFT s / prefill tok/s / draft tokens per round / quality, greedy\n")
print("| Type | prompt tok | " + " | ".join(f"{k} TTFT" for k in data) + " | best tok/round | DFlash2 65K tok/round | MTP tok/round | best pass |")
print("|---|---:|" + "---:|" * (len(data) + 4))
for t in types:
    b = data[list(data)[0]][t]
    print(f"| {t} | {b['ptok']:.0f} | " + " | ".join(f(data[k][t]["ttft"], 3) for k in data) +
          f" | {f(b['tpr'], 2)} | {f(data['TF DFlash2 65K (baseline)'][t]['tpr'], 2)} | {f(data.get('TF MTP 65K', {}).get(t, {}).get('tpr'), 2)} | {b['ok']}/{b['n']} |")
for name in ["perf_best262k.json", "perf_p_base.json"]:
    p = load(name)
    if not p: continue
    print(f"\n### {name}\n")
    if p["ttft"]:
        print("| prompt tok | TTFT s (cold) | prefill tok/s |\n|---:|---:|---:|")
        for e in p["ttft"]:
            print(f"| {e['prompt_tokens']:,} | {e['ttft_s_median']:.3f} | {e['prefill_tok_s']:,.0f} |")
    if p["users"]:
        print("\n| users | aggregate tok/s (median) | per stream (median) | runs (agg) |\n|---:|---:|---:|---|")
        for e in p["users"]:
            print(f"| {e['users']} | {e['agg_tok_s_median']:.1f} | {e['per_stream_median']:.1f} | {', '.join(str(r['agg_tok_s']) for r in e['reps'])} |")
for name in ["perf_best262k.json", "perf_best262k_n250k.json", "perf_best_n500k.json"]:
    p = load(name)
    if p and p["needle"]:
        for e in p["needle"]:
            print(f"needle {name}: " + json.dumps(e))
