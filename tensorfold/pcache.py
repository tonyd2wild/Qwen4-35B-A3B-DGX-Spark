#!/usr/bin/env python3
"""Prompt-cache test. Usage: pcache.py BASE MODEL LABEL [--doc 9000]
Same long document, three requests (greedy, thinking off, 96 out):
  q1 cold: doc + question 1;  q2: same doc + question 2 (prefix hit);  q3: q1's turn + assistant reply + follow-up (multi-turn hit)
  q1 again (exact repeat). Records TTFT and the texts so a cache-on run can be gated against a cache-off run.
Writes ~/tf-speedrun/raw/pcache_<LABEL>.json"""
import json, os, sys, time, urllib.request, argparse, subprocess
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("model"); ap.add_argument("label")
ap.add_argument("--doc", type=int, default=9000); A = ap.parse_args(); BASE = A.base.rstrip("/")
FILL = ["The quick brown fox jumps over the lazy dog near the riverbank at dawn. ",
        "A courier crossed the old stone bridge with a parcel of maps and a lantern. ",
        "Rain tapped on the greenhouse roof while the tomatoes ripened in neat rows. ",
        "The engineer logged each reading twice before the night shift took over. "]
reps = int(A.doc / 16.1)
DOC = (f"[report {A.label}-{A.doc}] The warehouse code is KESTREL-42. " + "".join(FILL[i % 4] for i in range(reps // 2)) +
       "The backup generator is in bay 7. " + "".join(FILL[i % 4] for i in range(reps - reps // 2)))


def chat(messages, max_tokens=96):
    body = {"model": A.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none", "temperature": 0}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; usage = {}; txt = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]": continue
            ev = json.loads(line[5:].strip())
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices") or []:
                c = (ch.get("delta") or {}).get("content") or ""
                if c:
                    first = first or time.perf_counter(); txt.append(c)
    return {"ttft_s": round(first - t0, 3), "prompt_tokens": usage.get("prompt_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "text": "".join(txt)}


subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"])
chat([{"role": "user", "content": "Say hi."}], 8)
out = {"label": A.label, "doc_tokens_target": A.doc}
m1 = [{"role": "user", "content": DOC + "\n\nWhat is the warehouse code? Answer in one sentence."}]
out["q1_cold"] = chat(m1)
out["q2_same_doc"] = chat([{"role": "user", "content": DOC + "\n\nWhere is the backup generator? Answer in one sentence."}])
out["q3_followup"] = chat(m1 + [{"role": "assistant", "content": out["q1_cold"]["text"]},
                                {"role": "user", "content": "And where is the backup generator? One sentence."}])
out["q1_repeat"] = chat(m1)
for k in ("q1_cold", "q2_same_doc", "q3_followup", "q1_repeat"):
    print(k, out[k]["ttft_s"], "s  prompt", out[k]["prompt_tokens"], "cached", out[k]["cached"], "|", out[k]["text"][:70].replace("\n", " "))
json.dump(out, open(os.path.expanduser(f"~/tf-speedrun/raw/pcache_{A.label}.json"), "w"), indent=1)
