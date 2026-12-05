#!/usr/bin/env python3
"""Grammar checks: tool_choice required, and response_format json_schema on a free-form request. Usage: gram.py BASE MODEL"""
import json, sys, time, urllib.request
BASE, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                         "required": ["city", "unit"]}}}]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
          "landmarks": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}},
          "required": ["city", "population", "landmarks"], "additionalProperties": False}


def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"}, time.perf_counter() - t0


base = {"model": MODEL, "max_tokens": 256, "temperature": 0, "reasoning_effort": "none"}
r, dt = post(dict(base, messages=[{"role": "user", "content": "Tell me a short joke."}], tools=TOOLS, tool_choice="required"))
if "error" in r: print("tool_choice required:", r["error"])
else:
    m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
    ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and isinstance(json.loads(tc[0]["function"]["arguments"]), dict)
    print("tool_choice required:", "OK" if ok else "FAIL", json.dumps(tc)[:160], f"{dt:.2f}s")
r, dt = post(dict(base, messages=[{"role": "user", "content": "Describe Paris."}],
                  response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": SCHEMA, "strict": True}}))
if "error" in r: print("json_schema:", r["error"])
else:
    txt = r["choices"][0]["message"]["content"]
    try:
        o = json.loads(txt); ok = set(o) == {"city", "population", "landmarks"} and isinstance(o["population"], int) and len(o["landmarks"]) == 3
    except Exception as e:
        ok = False
    u = r.get("usage", {})
    print("json_schema free-form:", "OK" if ok else "FAIL", txt[:160].replace("\n", " "), f"{u.get('completion_tokens')} tok {dt:.2f}s")
