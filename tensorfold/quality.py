#!/usr/bin/env python3
"""Quality exam for a lossy checkpoint: 75 auto-graded items (arithmetic, sorting, JSON extraction) + 100 short open prompts.
Greedy, thinking off. Usage: quality.py BASE MODEL LABEL  -> raw/quality_<LABEL>.json
          quality.py --cmp REF_LABEL CAND_LABEL    (accuracy side by side + first-divergence top-1 agreement)"""
import json, os, random, re, sys, time, urllib.request
R = os.path.expanduser("~/tf-speedrun/raw/")
TOPICS = ("photosynthesis|a hash table|inflation|the water cycle|TCP|a compiler|vaccines|compound interest|a black hole|recursion|"
          "the stock market|DNA|a neural network|plate tectonics|an API|supply and demand|the immune system|a database index|"
          "gravity|public-key encryption|a virtual machine|antibiotics|the greenhouse effect|a mutex|GDP|evolution|a load balancer|"
          "the scientific method|a transistor|machine learning|a solar eclipse|version control|a mortgage|an operating system|"
          "the placebo effect|a binary search|ocean tides|a container image|entropy|a credit score|DNS|a heat pump|a stack overflow|"
          "the Doppler effect|a unit test|osmosis|a cache|a tax deduction|GPS|a race condition").split("|")
NAMES = "Ava Brooks|Liam Chen|Maya Patel|Noah Kim|Zoe Rivera|Ethan Wright|Iris Novak|Owen Diaz|Lena Fischer|Caleb Stone".split("|")
CITIES = "Denver|Austin|Portland|Boston|Tampa|Omaha|Tucson|Raleigh|Fresno|Albany".split("|")


def items():
    rng = random.Random(20261204)
    out = []
    for _ in range(25):
        a, b, c, d = rng.randint(12, 99), rng.randint(12, 99), rng.randint(100, 999), rng.randint(100, 999)
        out.append(("arith", f"Compute {a} * {b} + {c} - {d}. Reply with only the final number.", a * b + c - d, 64))
    for _ in range(25):
        xs = rng.sample(range(100, 1000), 7)
        out.append(("sort", f"Sort these numbers in ascending order: {', '.join(map(str, xs))}. Reply with only the sorted numbers separated by commas.", sorted(xs), 64))
    for _ in range(25):
        n, c, age, oid = rng.choice(NAMES), rng.choice(CITIES), rng.randint(19, 78), rng.randint(10000, 99999)
        txt = f"Customer {n}, aged {age}, placed order #{oid} from {c} last Tuesday and asked for gift wrapping."
        out.append(("extract", f"{txt}\nReturn only a JSON object with keys name (string), city (string), age (integer), order_id (integer).",
                    {"name": n, "city": c, "age": age, "order_id": oid}, 96))
    for t in TOPICS:
        out.append(("open", f"In one sentence, what is {t}?", None, 48))
        out.append(("open", f"Give one practical, specific tip related to {t}.", None, 48))
    return out


def grade(kind, want, text):
    if kind == "arith":
        nums = re.findall(r"-?\d[\d,]*", text)
        return bool(nums) and nums[-1].replace(",", "") == str(want)
    if kind == "sort":
        return [int(x) for x in re.findall(r"\d+", text)] == want
    if kind == "extract":
        m = re.search(r"\{.*\}", text, re.S)
        try: return json.loads(m.group(0)) == want
        except Exception: return False
    return None


def run(base, model, label):
    res, t0 = [], time.time()
    for kind, prompt, want, mt in items():
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0, "reasoning_effort": "none"}
        req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
        res.append({"kind": kind, "prompt": prompt, "text": text, "ok": grade(kind, want, text)})
    json.dump({"label": label, "items": res}, open(R + f"quality_{label}.json", "w"), indent=1)
    for k in ("arith", "sort", "extract"):
        xs = [x for x in res if x["kind"] == k]
        print(f"{label} {k}: {sum(x['ok'] for x in xs)}/{len(xs)}")
    print(f"{label}: {len(res)} items in {time.time() - t0:.0f}s")


def cmp(a, b):
    A, B = (json.load(open(R + f"quality_{x}.json"))["items"] for x in (a, b))
    for k in ("arith", "sort", "extract"):
        xa, xb = [x for x in A if x["kind"] == k], [x for x in B if x["kind"] == k]
        print(f"{k:8s} {a} {sum(x['ok'] for x in xa)}/{len(xa)}   {b} {sum(x['ok'] for x in xb)}/{len(xb)}")
    agree = div = same = 0
    for x, y in zip(A, B):
        wa, wb = x["text"].split(), y["text"].split()
        pre = 0
        for p, q in zip(wa, wb):
            if p != q: break
            pre += 1
        agree += pre; same += wa == wb; div += wa != wb
    print(f"identical replies {same}/{len(A)}; words agreed before first divergence {agree}, divergences {div}: "
          f"top-1 agreement (per word) {1 - div / (agree + div):.4f}")


if sys.argv[1] == "--cmp": cmp(sys.argv[2], sys.argv[3])
else: run(*sys.argv[1:4])
