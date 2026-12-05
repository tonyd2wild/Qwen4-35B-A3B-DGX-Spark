#!/usr/bin/env python3
"""Run the frozen prompt suite against an OpenAI-compatible server.
Usage: run_suite.py BASE MODEL LABEL greedy|sampled [--runs N] [--ids a,b] [--effort none|high] [--max-tokens N] [--rf]
Writes ~/tf-speedrun/raw/suite_<LABEL>_<mode>.json. Decode tok/s = (completion_tokens-1)/(last-first token time).
"""
import json, os, re, sys, time, statistics, subprocess, tempfile, urllib.request, argparse, datetime

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("model"); ap.add_argument("label"); ap.add_argument("mode", choices=["greedy", "sampled"])
ap.add_argument("--runs", type=int, default=1); ap.add_argument("--ids", default="")
ap.add_argument("--effort", default="none"); ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--rf", action="store_true", help="also send response_format json_schema on JSON prompts")
ap.add_argument("--tag", default="")
A = ap.parse_args()
BASE = A.base.rstrip("/")
SUITE = json.load(open(os.path.expanduser("~/tf-speedrun/prompts/suite.json")))["prompts"]
if A.ids:
    keep = set(A.ids.split(","))
    SUITE = [p for p in SUITE if p["id"] in keep or p["type"] in keep]


def stream(p, max_tokens):
    body = {"model": A.model, "messages": p["messages"], "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": A.effort}
    if A.mode == "greedy":
        body.update(temperature=0)
    else:
        body.update(temperature=0.7, top_p=0.8, top_k=20)
    if p.get("tools"):
        body.update(tools=p["tools"], tool_choice=p.get("tool_choice", "auto"))
    if A.rf and p.get("response_format"):
        body["response_format"] = p["response_format"]
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None
    content, reasoning, usage, tf, spec, finish = [], [], {}, {}, {}, None
    tcalls = {}
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"): usage = ev["usage"]
                if ev.get("tensorfold"): tf = ev["tensorfold"]
                if ev.get("speculative"): spec = ev["speculative"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"): finish = ch["finish_reason"]
                    dl = ch.get("delta") or {}
                    c = dl.get("content") or ""; rs = dl.get("reasoning_content") or dl.get("reasoning") or ""
                    got = bool(c or rs)
                    for tc in dl.get("tool_calls") or []:
                        got = True
                        slot = tcalls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"): slot["name"] += fn["name"]
                        if fn.get("arguments"): slot["arguments"] += fn["arguments"]
                    if got:
                        now = time.perf_counter()
                        first = first or now; last = now
                    content.append(c); reasoning.append(rs)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
    n = usage.get("completion_tokens", 0)
    out = {"ttft_s": round(first - t0, 4) if first else None, "prompt_tokens": usage.get("prompt_tokens"),
           "completion_tokens": n, "finish": finish,
           "decode_tok_s": (round((n - 1) / (last - first), 2) if first and last and last > first and n > 1
                            and not (tcalls and not "".join(content).strip()) else None),
           "e2e_s": round(time.perf_counter() - t0, 3), "content": "".join(content), "reasoning": "".join(reasoning),
           "tool_calls": [tcalls[k] for k in sorted(tcalls)]}
    if tf:
        out["tf_tok_s"] = tf.get("tokens_per_second"); out["tf_prefill_s"] = tf.get("prefill_seconds")
    if spec:
        out["tokens_per_round"] = spec.get("tokens_per_round"); out["accepted"] = spec.get("accepted"); out["drafted"] = spec.get("drafted")
    return out


def strip_fence(s):
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", s, re.S)
    return m.group(1) if m else s.strip()


def type_ok(v, sch):
    t = sch.get("type")
    return {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
            "array": isinstance(v, list), "object": isinstance(v, dict)}.get(t, True)


def check(p, r):
    c = p["check"]; k = c["kind"]; txt = r.get("content") or ""
    try:
        if k == "python_tests":
            code = strip_fence(txt)
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(code + "\n\nimport sys\n_t=[v for n,v in list(globals().items()) if n.startswith('test_') and callable(v)]\n"
                        "assert len(_t)>=5, 'fewer than 5 tests'\n[t() for t in _t]\nprint('PASS', len(_t))\n")
            pr = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=30)
            os.unlink(f.name)
            return pr.returncode == 0 and "PASS" in pr.stdout, (pr.stdout + pr.stderr)[-200:]
        if k == "rust_shape":
            code = strip_fence(txt)
            closed = re.search(r"```[a-zA-Z]*\n(.*?)```", txt, re.S) is not None
            ok = closed and "fn is_balanced" in code and code.count("#[test]") >= 6 and "Vec<char>" in code and "mod tests" in code
            return ok, "shape only (no rustc on box)"
        if k == "final":
            last = [l for l in txt.strip().splitlines() if "FINAL" in l.upper()]
            fl = last[-1] if last else ""
            return all(a in fl.replace("$", "").replace(",", "") for a in c["answer"]), fl[:80]
        if k == "min_words":
            return len(txt.split()) >= c["n"], f"{len(txt.split())} words"
        if k == "markdown_table":
            rows = [l for l in txt.splitlines() if l.strip().startswith("|")]
            return len(rows) >= c["rows"] + 2, f"{len(rows)} table lines"
        if k == "dialogue":
            q = txt.count('"') + txt.count("“")
            return q >= 10 and len(txt.split()) >= 200, f"{q} quotes, {len(txt.split())} words"
        if k == "short":
            s = len([x for x in re.split(r"[.!?]+\s", txt.strip()) if x.strip()])
            return 1 <= s <= c["max_sentences"], f"{s} sentences"
        if k == "json":
            obj = json.loads(strip_fence(txt))
            sch = c["schema"]
            missing = [x for x in sch["required"] if x not in obj]
            extra = [x for x in obj if x not in sch["properties"]]
            bad = [x for x in obj if x in sch["properties"] and not type_ok(obj[x], sch["properties"][x])]
            wrong = [x for x, v in c["expect"].items() if obj.get(x) != v]
            return not (missing or extra or bad or wrong), f"missing={missing} extra={extra} badtype={bad} wrong={wrong}"
        if k == "tool":
            tcs = r.get("tool_calls") or []
            if not tcs:
                return False, "no tool call: " + txt[:80]
            a = json.loads(tcs[0]["arguments"] or "{}")
            ok = tcs[0]["name"] == c["name"] and all(str(a.get(x)).lower() == str(v).lower() for x, v in c["args"].items())
            return ok and r.get("finish") == "tool_calls", f"{tcs[0]['name']}({json.dumps(a)}) finish={r.get('finish')}"
    except Exception as e:
        return False, f"check error: {e!r}"[:200]
    return False, "unknown check"


# warm-up, thrown away
stream({"messages": [{"role": "user", "content": "Say hi."}], "check": {"kind": "short", "max_sentences": 3}}, 16)
res = {"label": A.label, "mode": A.mode, "effort": A.effort, "runs": A.runs, "max_tokens": A.max_tokens, "rf": A.rf,
       "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "prompts": {}}
for p in SUITE:
    rr = []
    for i in range(A.runs):
        r = stream(p, max(A.max_tokens, 1024) if p["type"] in ("MATH", "CODE") else A.max_tokens)
        if "error" not in r:
            r["pass"], r["why"] = check(p, r)
        rr.append(r)
    good = [x for x in rr if "error" not in x]
    med = lambda key: (statistics.median([x[key] for x in good if x.get(key) is not None])
                       if any(x.get(key) is not None for x in good) else None)
    res["prompts"][p["id"]] = {"type": p["type"], "runs": rr, "ttft_s": med("ttft_s"), "decode_tok_s": med("decode_tok_s"),
                               "tokens_per_round": med("tokens_per_round"), "completion_tokens": med("completion_tokens"),
                               "prompt_tokens": med("prompt_tokens"), "pass": all(x.get("pass") for x in rr) if good else False}
    s = res["prompts"][p["id"]]
    print(f"{p['id']:16s} {p['type']:10s} ttft={s['ttft_s']} dec={s['decode_tok_s']} tpr={s['tokens_per_round']} "
          f"n={s['completion_tokens']} pass={s['pass']} {(good[0].get('why') if good else rr[0].get('error'))}", flush=True)
os.makedirs(os.path.expanduser("~/tf-speedrun/raw"), exist_ok=True)
fn = os.path.expanduser(f"~/tf-speedrun/raw/suite_{A.label}_{A.mode}{('_' + A.tag) if A.tag else ''}.json")
json.dump(res, open(fn, "w"), indent=1)
decs = [v["decode_tok_s"] for v in res["prompts"].values() if v["decode_tok_s"]]
print(f"MEAN decode {statistics.mean(decs):.2f} tok/s over {len(decs)} prompts; pass {sum(v['pass'] for v in res['prompts'].values())}/{len(res['prompts'])} -> {fn}")
