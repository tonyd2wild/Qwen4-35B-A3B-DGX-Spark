#!/usr/bin/env python3
"""Qwen4 DGX Spark benchmark: TTFT, decode tok/s (1 and N streams), vision, tool call.
Stdlib only. Usage: python3 bench_qwen4.py <base_url> <model> [image.jpg]
base_url has no /v1, e.g. http://127.0.0.1:8000. QUICK=1 runs only 2 single streams + 1 x4 run.
Decode tok/s = (completion_tokens - 1) / (last token time - first token time).
PRESENCE_PENALTY=none leaves presence_penalty out of every request (default 1.5, the model card's non-thinking value):
TensorFold's CUDA backend answers 400 to any non-zero presence or frequency penalty.
"""
import json, os, sys, time, base64, threading, urllib.request

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
IMG = sys.argv[3] if len(sys.argv) > 3 else None
PRESENCE = os.environ.get("PRESENCE_PENALTY", "1.5")

LONG_PROMPT = ("Write a detailed, multi-section technical essay (at least 1500 words) on the history of "
               "the GPU, from fixed-function graphics pipelines to modern AI accelerators. Use headings.")


def post(path, body, stream=False, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream_chat(messages, max_tokens=512, effort="none", extra=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "reasoning_effort": effort}
    if PRESENCE not in ("", "none"):
        body["presence_penalty"] = float(PRESENCE)
    if extra:
        body.update(extra)
    t0 = time.perf_counter()
    t_first = t_last = None
    content, reasoning, usage = [], [], None
    with post("/v1/chat/completions", body, stream=True) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                txt = d.get("content") or ""
                rs = d.get("reasoning_content") or d.get("reasoning") or ""
                if txt or rs:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    content.append(txt)
                    reasoning.append(rs)
    n = (usage or {}).get("completion_tokens", 0)
    ttft = (t_first - t0) if t_first else None
    decode = (n - 1) / (t_last - t_first) if (t_first and t_last and t_last > t_first and n > 1) else None
    return {"ttft_s": ttft, "completion_tokens": n, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "decode_tok_s": decode, "e2e_s": (t_last - t0) if t_last else None,
            "content": "".join(content), "reasoning": "".join(reasoning)}


def concurrent(n, max_tokens=512):
    res = [None] * n

    def run(i):
        res[i] = stream_chat([{"role": "user", "content": LONG_PROMPT + f" (Variant {i})"}], max_tokens)

    t0 = time.perf_counter()
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.perf_counter() - t0
    tot = sum(r["completion_tokens"] for r in res)
    return {"streams": n, "wall_s": wall, "total_tokens": tot, "aggregate_tok_s": tot / wall,
            "per_stream_decode_tok_s": [round(r["decode_tok_s"], 1) for r in res],
            "ttfts_s": [round(r["ttft_s"], 3) for r in res]}


def quick():
    import os
    out = {"single_stream": []}
    stream_chat([{"role": "user", "content": "Say hi."}], 32)
    for _ in range(2):
        r = stream_chat([{"role": "user", "content": LONG_PROMPT}], 512)
        out["single_stream"].append({"ttft_s": round(r["ttft_s"], 3), "tokens": r["completion_tokens"],
                                     "decode_tok_s": round(r["decode_tok_s"], 2)})
    out["x4"] = concurrent(4)
    print(json.dumps(out))


def main():
    import os
    if os.environ.get("QUICK"):
        return quick()
    out = {}
    # 0. warmup
    stream_chat([{"role": "user", "content": "Say hi."}], 32)

    # 1. plain chat (thinking off)
    r = stream_chat([{"role": "user", "content": "In one sentence, what is a DGX Spark?"}], 200)
    out["plain_chat"] = {"reply": r["content"], "ttft_s": r["ttft_s"], "tokens": r["completion_tokens"]}

    # 1b. thinking on (default high) short
    r = stream_chat([{"role": "user", "content": "What is 17*23? Answer with just the number."}], 2048, effort="high")
    out["thinking_chat"] = {"reply": r["content"], "reasoning_chars": len(r["reasoning"]),
                            "tokens": r["completion_tokens"], "decode_tok_s": r["decode_tok_s"]}

    # 2. single-stream decode x3
    singles = []
    for _ in range(3):
        r = stream_chat([{"role": "user", "content": LONG_PROMPT}], 512)
        singles.append({"ttft_s": round(r["ttft_s"], 3), "tokens": r["completion_tokens"],
                        "decode_tok_s": round(r["decode_tok_s"], 2), "prompt_tokens": r["prompt_tokens"]})
    out["single_stream"] = singles

    # 3. 4 concurrent
    out["x4"] = concurrent(4)

    # 4. TTFT with a longer prompt (~8K tokens)
    filler = ("The quick brown fox jumps over the lazy dog near the riverbank at dawn. " * 600)
    r = stream_chat([{"role": "user", "content": filler + "\nHow many times does the word 'fox' roughly appear? One line."}], 64)
    out["ttft_long_prompt"] = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft_s"], 3)}

    # 5. vision
    if IMG:
        b64 = base64.b64encode(open(IMG, "rb").read()).decode()
        r = stream_chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": "Describe this image in two sentences. What animal or object is the main subject?"}]}], 300)
        out["vision"] = {"reply": r["content"], "ttft_s": round(r["ttft_s"], 3), "prompt_tokens": r["prompt_tokens"]}

    # 6. tool call (non-stream)
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                             "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
    body = {"model": MODEL, "messages": [{"role": "user", "content": "What's the weather in Atlanta in fahrenheit?"}],
            "tools": tools, "tool_choice": "auto", "max_tokens": 1024,
            "reasoning_effort": "low"}
    with post("/v1/chat/completions", body) as resp:
        j = json.load(resp)
    m = j["choices"][0]["message"]
    out["tool_call"] = {"tool_calls": m.get("tool_calls"), "content": m.get("content"),
                        "finish_reason": j["choices"][0]["finish_reason"]}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
