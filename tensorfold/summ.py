import json, sys, statistics
for f in sys.argv[1:]:
    d = json.load(open(f))["prompts"]; by = {}
    for v in d.values(): by.setdefault(v["type"], []).append(v)
    dec = [v["decode_tok_s"] for v in d.values() if v["decode_tok_s"]]
    parts = []
    for t, vs in by.items():
        dd = [x["decode_tok_s"] for x in vs if x["decode_tok_s"]] or [0]
        tp = [x["tokens_per_round"] or 0 for x in vs]
        parts.append(f"{t[:5]} {statistics.mean(dd):.1f}/{statistics.mean(tp):.2f}")
    print(f.split("suite_")[1][:-5], f"MEAN {statistics.mean(dec):.2f}", "pass", sum(v["pass"] for v in d.values()), "|", " ".join(parts))
