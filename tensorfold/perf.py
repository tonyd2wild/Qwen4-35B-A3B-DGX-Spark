#!/usr/bin/env python3
"""TTFT/prefill ladder (cold: page cache dropped before each), throughput 1/2/4/8 users, needle.
Usage: perf.py BASE MODEL LABEL [--ttft 200,2000,9000,32000,128000] [--users 1,2,4,8] [--needle 32000,128000] [--needle-reps 3]
Writes ~/tf-speedrun/raw/perf_<LABEL>.json"""
import json, os, sys, time, uuid, threading, subprocess, statistics, urllib.request, argparse, datetime
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("model"); ap.add_argument("label")
ap.add_argument("--ttft", default="200,2000,9000,32000,128000"); ap.add_argument("--users", default="1,2,4,8")
ap.add_argument("--needle", default=""); ap.add_argument("--needle-reps", type=int, default=3)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--no-drop", action="store_true", help="TTFT without dropping the page cache (warm n-gram table)")
A = ap.parse_args(); BASE = A.base.rstrip("/")
GPU = ("Write a detailed, multi-section technical essay (at least 1500 words) on the history of the GPU, from "
       "fixed-function graphics pipelines to modern AI accelerators. Use headings.")
FILL = ["The quick brown fox jumps over the lazy dog near the riverbank at dawn. ",
        "A courier crossed the old stone bridge with a parcel of maps and a lantern. ",
        "Rain tapped on the greenhouse roof while the tomatoes ripened in neat rows. ",
        "The engineer logged each reading twice before the night shift took over. "]


def filler(tokens):
    reps = max(1, int(tokens / 16.1)); return "".join(FILL[i % 4] for i in range(reps))


def drop():
    return subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]).returncode == 0


def chat(content, max_tokens, temp=0.0, extra=None):
    body = {"model": A.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none", "temperature": temp}
    if temp: body.update(top_p=0.8, top_k=20)
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; usage = {}; tf = {}; spec = {}; txt = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]": continue
            ev = json.loads(line[5:].strip())
            if ev.get("usage"): usage = ev["usage"]
            if ev.get("tensorfold"): tf = ev["tensorfold"]
            if ev.get("speculative"): spec = ev["speculative"]
            for ch in ev.get("choices") or []:
                c = (ch.get("delta") or {}).get("content") or ""
                if c:
                    now = time.perf_counter(); first = first or now; last = now; txt.append(c)
    n = usage.get("completion_tokens", 0)
    return {"ttft_s": first - t0 if first else None, "prompt_tokens": usage.get("prompt_tokens"), "n": n,
            "decode": (n - 1) / (last - first) if first and last and last > first and n > 1 else None,
            "tf_prefill_s": tf.get("prefill_seconds"), "tpr": spec.get("tokens_per_round"), "text": "".join(txt)}


out = {"label": A.label, "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "ttft": [], "users": [], "needle": []}
chat("Say hi.", 8)
def do_ttft():
    for tgt in [int(x) for x in A.ttft.split(",") if x]:
        runs = []
        for i in range(A.runs if tgt <= 32000 else 1):
            ok = (not A.no_drop) and drop(); time.sleep(1)
            r = chat(f"[{uuid.uuid4().hex}] " + filler(tgt) + "\nSummarize the text above in one line.", 16)
            runs.append({"ttft_s": round(r["ttft_s"], 3), "prompt_tokens": r["prompt_tokens"], "cold": ok,
                         "prefill_tok_s": round(r["prompt_tokens"] / r["ttft_s"], 1),
                         "tf_prefill_tok_s": round(r["prompt_tokens"] / r["tf_prefill_s"], 1) if r["tf_prefill_s"] else None})
        med = statistics.median([x["ttft_s"] for x in runs])
        e = {"target": tgt, "prompt_tokens": runs[0]["prompt_tokens"], "ttft_s_median": med,
             "prefill_tok_s": round(runs[0]["prompt_tokens"] / med, 1), "runs": runs}
        out["ttft"].append(e); print(json.dumps({k: e[k] for k in e if k != "runs"}), flush=True)
def do_users():
    for n in [int(x) for x in A.users.split(",") if x]:
        reps = []
        for rep in range(A.runs):
            res = [None] * n
            def run(i):
                res[i] = chat(GPU + f" (Variant {rep}-{i})", 512, temp=0.7)
            t0 = time.perf_counter(); th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
            [t.start() for t in th]; [t.join() for t in th]; wall = time.perf_counter() - t0
            tot = sum(r["n"] for r in res)
            reps.append({"agg_tok_s": round(tot / wall, 2), "per_stream": [round(r["decode"], 1) for r in res],
                         "ttfts": [round(r["ttft_s"], 3) for r in res], "tpr": [r["tpr"] for r in res]})
        aggs = sorted(x["agg_tok_s"] for x in reps)
        e = {"users": n, "agg_tok_s_median": statistics.median(aggs),
             "per_stream_median": statistics.median([s for x in reps for s in x["per_stream"]]), "reps": reps}
        out["users"].append(e); print(json.dumps({k: e[k] for k in e if k != "reps"}), flush=True)
do_users(); do_ttft()
for tgt in [int(x) for x in A.needle.split(",") if x]:
    for rep in range(A.needle_reps):
        drop(); time.sleep(1)
        code = f"{uuid.uuid4().hex[:4].upper()}-{tgt % 97}"
        reps_ = max(1, int(tgt / 16.1)); half = reps_ // 2
        body = (f"Remember this: the secret code is BLUE-OTTER-{code}.\n" + "".join(FILL[i % 4] for i in range(half)) +
                "\nA second fact: the meeting room is number 314.\n" + "".join(FILL[i % 4] for i in range(reps_ - half)) +
                "\nWhat is the secret code, and what is the meeting room number? Answer in one line.")
        try:
            r = chat(body, 48)
            ok = f"BLUE-OTTER-{code}" in r["text"] and "314" in r["text"]
            e = {"target": tgt, "rep": rep, "prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft_s"], 2),
                 "prefill_tok_s": round(r["prompt_tokens"] / r["ttft_s"], 1), "ok": ok, "reply": r["text"][:120]}
        except Exception as ex:
            e = {"target": tgt, "rep": rep, "err": repr(ex)[:300]}
        out["needle"].append(e); print(json.dumps(e), flush=True)
fn = os.path.expanduser(f"~/tf-speedrun/raw/perf_{A.label}.json")
json.dump(out, open(fn, "w"), indent=1); print("->", fn)
