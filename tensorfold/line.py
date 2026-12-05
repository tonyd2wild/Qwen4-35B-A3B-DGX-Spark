import json, sys, os, statistics, difflib
R = os.path.expanduser("~/tf-speedrun/raw/")
L, desc = sys.argv[1], sys.argv[2]
s = json.load(open(R + f"suite_{L}_greedy.json"))["prompts"]
ref = json.load(open(R + "suite_tfplain_greedy.json"))["prompts"]
by = {}
for v in s.values(): by.setdefault(v["type"], []).append(v)
dec = [v["decode_tok_s"] for v in s.values() if v["decode_tok_s"]]
ident = sum((s[k]["runs"][0].get("content"), s[k]["runs"][0].get("tool_calls")) == (ref[k]["runs"][0].get("content"), ref[k]["runs"][0].get("tool_calls")) for k in s if k in ref)
t = lambda ty: statistics.mean([x["decode_tok_s"] for x in by[ty] if x["decode_tok_s"]])
p = json.load(open(R + f"perf_{L}.json")) if os.path.exists(R + f"perf_{L}.json") else {"users": [], "ttft": []}
u = {e["users"]: e["agg_tok_s_median"] for e in p["users"]}
tt = {e["target"]: e["ttft_s_median"] for e in p["ttft"]}
tok = sum(v["completion_tokens"] - 1 for v in s.values() if v["decode_tok_s"])
sec = sum((v["completion_tokens"] - 1) / v["decode_tok_s"] for v in s.values() if v["decode_tok_s"])
tpr = statistics.mean([v["tokens_per_round"] for v in s.values() if v["tokens_per_round"] and v["decode_tok_s"]])
print(f"{L}\tmean {statistics.mean(dec):.2f}\twtd {tok / sec:.2f}\ttpr {tpr:.2f}\tcode {t('CODE'):.1f}\tprose {t('PROSE'):.1f}\tnarr {t('NARRATIVE'):.1f}\tjson {t('JSON'):.1f}\t"
      f"pass {sum(v['pass'] for v in s.values())}/16 ident {ident}/16\t4u {u.get(4)}\t8u {u.get(8)}\t9K {tt.get(9000)} 32K {tt.get(32000)}\t{desc}")
