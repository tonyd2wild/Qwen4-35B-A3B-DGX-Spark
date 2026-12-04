#!/usr/bin/env python3
"""SPEED vs CONTEXT A/B bench for Qwen4 on a DGX Spark.
Usage: python3 ab_bench.py <base_url> <model> <label>    e.g. http://127.0.0.1:8000 qwen4-35b-a3b-fp8 "CONTEXT util0.68"
base_url has no /v1. The cold long-prompt test drops the page cache with `sudo -n`; without passwordless
sudo it still runs and records dropped_caches=false."""
import sys, os, json, time, uuid, subprocess, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE, MODEL, LABEL = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], BASE, MODEL]
import bench_qwen4 as b

FILLER = "The quick brown fox jumps over the lazy dog near the riverbank at dawn. " * 560


def ttft_long():
    nonce = uuid.uuid4().hex  # unique prefix -> no prefix-cache hit
    r = b.stream_chat([{"role": "user", "content": f"[{nonce}] " + FILLER + "\nSummarize the text above in one line."}], 32)
    return {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft_s"], 3)}


def drop_caches():
    return subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]).returncode == 0


out = {"label": LABEL}
b.stream_chat([{"role": "user", "content": "Say hi."}], 16)  # warmup
shorts = []
for _ in range(3):
    r = b.stream_chat([{"role": "user", "content": f"[{uuid.uuid4().hex[:8]}] In one sentence, what is unified memory?"}], 64)
    shorts.append(r["ttft_s"])
out["ttft_short_s"] = {"median": round(statistics.median(shorts), 3), "runs": [round(x, 3) for x in shorts]}
singles = []
for _ in range(3):
    r = b.stream_chat([{"role": "user", "content": b.LONG_PROMPT}], 512)
    singles.append(r["decode_tok_s"])
out["single_decode_tok_s"] = {"mean": round(statistics.mean(singles), 2), "runs": [round(x, 2) for x in singles]}
out["x4"] = b.concurrent(4)
ok = drop_caches()
time.sleep(2)
out["ttft_8k_cold"] = dict(ttft_long(), dropped_caches=ok)
out["ttft_8k_warm"] = [ttft_long() for _ in range(2)]
print(json.dumps(out, indent=1))
