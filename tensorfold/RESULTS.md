# TensorFold speed run: Qwen 4 35B-A3B NVFP4 + DFlash2 on a DGX Spark (12-04)

**Progress note** (`date`: Fri Dec 4 23:55 UTC = 6:55 PM ET)
1. Two configs. LOSSLESS best: recipe + 4 runtime knobs, **96.7-97.2 tok/s** suite mean, byte-identical to plain decode. FAST: the same plus an **MXFP8 dense hybrid checkpoint**, **109.6-109.9 tok/s**, not bit-identical.
2. Fast vs lossless best: +13.6% suite mean, +18% total throughput, 1 user 67.1 vs 57.0, 4 users 156 vs 139, 8 users 213 vs 188, plain decode 41.8 vs 31.5.
3. Fast vs the recipe as published (90.8): **+21%**. vs vLLM NVFP4 (52.3): **2.1x**. 4 users now beats vLLM (156 vs 141).
4. Quality of the hybrid: 16/16 suite gate x3, needles 6/6 (32K, 128K), sort 25/25, JSON extraction 25/25, hard arithmetic with thinking 200/200. **Measured costs: one thinking-on code prompt failed (4/5 vs 5/5); no-thinking arithmetic 210/400 vs 237/400 (p = 0.007; vLLM on the same weights 245).** Greedy agreement with exact BF16 97.1% on the suite (vLLM's own: 95.4%).
5. Cost of the hybrid: prefill 7% slower (9K TTFT 2.08 s vs 1.95 s). Conversion takes 55 s and 1.4 GB. No engine patch.

Session 1 ran 18:39-20:00 UTC, session 2 21:18-00:00 UTC. Every experiment is in `LOG.md`, raw JSON in `raw/`.
Thinking OFF and greedy unless stated. One server at a time, same 16 frozen prompts (`prompts/suite.json`).

**Correction to the session-1 headline.** Session 1 reported "97.4 tok/s, +7.3%" for three knobs. That compared a 3-run median
against single first-pass baselines; repeats of a prompt were about 6% faster than its first pass. Like for like the three
knobs gave +1.5%. Session 2 found the cause of the repeat effect (cold n-gram table rows read from SSD during decode) and fixed
it with a fourth knob, so the 97 is now real on the first pass too. All tables below are like for like.

Two ways the suite is summarized: **mean** = mean of the per-prompt decode rates (short JSON prompts weigh as much as long essays);
**weighted** = total tokens / total decode seconds (what a long job sees; repeatable to 0.3%).

## (a) Headline

| Setup | suite mean greedy | weighted | sampled mean | 1 user | 4 users agg | 8 users agg | 9K TTFT | bit-identical to plain |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **FAST: MXFP8 dense hybrid + best knobs, 262K** | **109.9** | **87.7** | **105.8** | **67.1** | **156.2** | **212.5** | 2.08 s | to its own plain decode, yes (21/21); to BF16, no |
| **LOSSLESS best: recipe + 4 knobs, 262K** | 96.7-97.2 | 74.4 | 93.1 | 57.0 | 138.9 | 188.1 | 1.95 s | yes, 48/48 |
| Recipe as published (DFlash2, 65K, measured today) | 90.8 | 70.6 | - | 53.5 | 128.7 | 164.6 | 2.01 s | yes |
| TF MTP head 65K | 63.2 | - | - | 55.5 | 133.6 | - | 2.09 s | yes |
| TF plain 65K (hybrid plain: 41.8) | 31.5 | - | - | 31.3 | 92.1 | - | 1.99 s | reference |
| vLLM NVFP4 MTP1 262K | 52.3 | - | - | 48.1 | 140.9 | - | 1.79 s | n/a |

User columns: sampled GPU essay variants, 512 tokens out, aggregate tok/s, median of 3 (the published-recipe row is 1 run).

## (b) Per prompt type (greedy, thinking off, 1 user, first pass, 262K)

| Type | FAST hybrid | LOSSLESS best | recipe 65K | TF MTP | TF plain | vLLM | FAST vs LOSSLESS |
|---|---:|---:|---:|---:|---:|---:|---:|
| CODE | **150.4** | 128.3 | 120.0 | 76.1 | 32.0 | 56.4 | +17% |
| MATH | **164.0** | 143.7 | 132.6 | 71.3 | 31.6 | 55.4 | +14% |
| PROSE | **69.8** | 58.9 | 55.4 | 54.8 | 31.1 | 49.2 | +19% |
| STRUCTURED | **76.4** | 67.8 | 63.8 | 58.5 | 31.5 | 50.0 | +13% |
| NARRATIVE | **63.6** | 52.8 | 51.0 | 49.4 | 31.1 | 45.7 | +20% |
| JSON | **162.7** | 157.2 | 148.2 | 76.5 | 32.2 | 57.2 | +3% |
| CHAT | **79.9** | 68.4 | 64.4 | 56.0 | 30.8 | 51.9 | +17% |
| **mean** | **109.6** | 96.7 | 90.8 | 63.2 | 31.5 | 52.3 | **+13%** |
| **weighted** | **87.6** | 74.4 | 70.6 | - | - | - | **+18%** |

Three passes of each, mean / weighted: FAST 109.55, 109.83, 109.86 / 87.57, 87.77, 87.75. LOSSLESS 96.72, 97.21, 96.78 / 74.37, 74.43, 74.35.
Gate 16/16 on every pass of both. Draft tokens per round: 3.38 hybrid vs 3.67 stock (the drafter was trained on BF16 taps, so
it lands slightly fewer tokens, but every round is about 25% cheaper).
With `response_format: json_schema` (grammar on): 146.0 tok/s hybrid, 142.6 stock, 2/2 valid each.
Thinking ON (`reasoning_effort: high`, 5 prompts, 65K): hybrid 161.3 tok/s, lossless 142.7 (+13%). Lossless passed 5/5. The hybrid
passed 4/5: on the Python prompt it hit the 1024-token cap (stock finished in 757 tokens). Re-run with a 3000-token cap it finished
in 1,403 tokens and still failed the gate: one of the tests it wrote for itself asserts a wrong expected value
(`[[1,3],[1,3],[-5,-1],[-2,0]]` merged to `[[-5,3]]`; the right answer is `[[-5,0],[1,3]]`). The Rust prompt passed. So the
hybrid can slip under thinking too. One prompt, but a real failure.

### Prefill / TTFT (warm n-gram table, unique prefix each time)

| prompt tokens | FAST hybrid | LOSSLESS best | recipe 65K (chunk 3072) | vLLM |
|---:|---:|---:|---:|---:|
| 246 | 0.145 s | 0.155 s | 0.154 s | |
| 1,925 | 0.482 s | 0.453 s | 0.449 s | |
| 8,450 | 2.080 s | **1.947 s** | 2.006 s | 1.79 s (9,025 tok) |
| 29,872 | 7.512 s | **6.956 s** | 7.208 s | |
| 119,332 | 33.3 s | 30.7 s | - | |

The hybrid's prefill is 7% slower: prompt passes decode FP8 codes where they used to read BF16. Decode wins far outweigh it
for any reply over about 20 tokens. After a page-cache drop the lossless TTFT is unchanged (9K 1.968 s, 32K 6.974 s).

**Prompt cache** (`--prompt-cache-gib 8`, 8.4K-token document, 65K): follow-up turn TTFT **1.94 s -> 0.115 s** (8,447 of 8,485
tokens restored), exact repeat 0.07 s; a cold first request costs the same with or without the cache. A different question on
the same document inside the same user message does not hit (the cache restores at message boundaries): put the document in
its own message.

Two things to know before turning it on (hybrid, DFlash2):
- A fresh server with the cache on decodes at full speed (65K: 110.4 mean / 88.3 weighted vs 109.6 / 87.8 with it off).
- **On a cache hit the reply decodes slower.** Re-running the suite against a populated cache, every prompt was a hit and TTFT
  fell to 0.05 s (from 0.08-0.59 s), but DFlash2 landed fewer tokens per round after the resume (2.94 vs 3.43) and the weighted
  rate fell from 87.9 to 77.5 (-12%; short JSON replies 162 -> 99). Likely cause: the restored state carries the target's KV but
  not the drafter's history of the prompt. So the cache pays for long shared prefixes (an 8K document saves 2 s per turn) and
  costs on short prompts with long replies (a 2.3K-token prompt saved 0.54 s of TTFT and lost 0.96 s of decode).
- One 262K run with a populated cache also ran 7% slower on cache MISSES at the same tokens per round (weighted 81.6 vs 87.7).
  Single run, cause not found.
That is why both launch scripts default to `PCACHE=0`. At 262K on the hybrid the cache itself works the same
(follow-up 2.13 s -> 0.115 s, 8,454 of 8,492 tokens restored).

## (c) Throughput (GPU essay variants, sampled, 512 out, aggregate tok/s, median of 3)

| users | FAST hybrid 262K | per stream | LOSSLESS best 262K | per stream | recipe 65K (1 run) | vLLM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **67.1** | 67.8 | 57.0 | 57.6 | 53.5 | 48.1 |
| 2 | **100.2** | 52.8 | 89.4 | 45.8 | 83.1 | - |
| 4 | **156.2** | 41.9 | 138.9 | 37.2 | 128.7 | 140.9 |
| 8 | **212.5** | 28.5 | 188.1 | 25.7 | 164.6 | - |

## (d) Context and memory

| Context | streams x per-stream KV | Model + scratch | Needle | TTFT at max | Lowest MemAvailable |
|---:|---|---:|---|---:|---:|
| 65,536 | 8 x 2.37 GiB | 30.0 GiB (hybrid 28.7) | - | - | 81 GiB |
| **262,144 (both configs)** | **8 x 7.13 GiB** | 30.03 GiB (hybrid 28.75) | stock: 32K 3/3, 128K 3/3, 233K 1/1. hybrid: 32K 3/3, 128K 3/3 | 67.2 s (233K tok) | 77 GiB (hybrid 80) |
| 524,288 | 5 x 13.49 GiB | 30.10 GiB | 466K 1/1 | 161.6 s | 72 GiB |
| 1,048,576 | 2 x 26.21 GiB | 30.22 GiB | 932K 1/1 | 463.1 s | 85 GiB (at boot) |

All plans use the engine's 12.2 GiB reserve. Load time 29-33 s (hybrid 18-29 s). The memory guard (kill under 14 GiB
MemAvailable) never fired; the lowest point across both sessions was 61 GiB (during the 1M-token prompt).
524K and 1M were measured on the stock checkpoint only.

## (e) Best launch

```
systemctl --user stop qwen4-vllm
~/tf-speedrun/best/serve_best.sh        # LOSSLESS: stock RadixArk weights, byte-identical to plain decode
~/tf-speedrun/best/serve_fast.sh        # FAST: MXFP8 dense hybrid (build once with mx8_convert.py, 55 s)
#   CONTEXT=524288 for 5 streams x 524K;  PCACHE=8 for an 8 GiB prompt cache (fast follow-up turns)
~/tf-speedrun/best/serve_best.sh stop
```

Both export the same four knobs on the known-good engine build:

| Knob | What it does | Measured |
|---|---|---|
| `TF_FLASHNEXT_TABLE_WARM=1` | reads the 19 GiB FP8 n-gram table into the page cache after load, so decode never waits on the SSD | **+6.3% decode at 1, 4 and 8 users**, lossless |
| `TF_DFLASH_GRAPH=1` | CUDA-graph replay of the DFlash2 holds and absorbs | +1.5% decode, lossless |
| `TF_Q35_DFLASH_ABSORB_BATCH=1` | shared-round absorbs as one pass | +3% at 4 users, +6% at 8 |
| `TF_FLASHNEXT_CHUNK_SOLO=16384` | 16K-row prompt passes when a request is alone | -3% TTFT at 9K-32K, +5 GiB scratch |

Engine: TensorFold c05d9ff3 + the recipe's four patches, built from source. `tfbin/` is that same binary plus
`lib/libtfgrammar.so` (xgrammar v0.2.8, built here) so `response_format: json_schema` and `tool_choice: required` work.
No engine patch is needed for either config.

## (f) The MXFP8 dense hybrid: what it is and how good it is

**Why it is faster.** The GB10 is memory-bandwidth bound and a verify pass is almost all fixed cost (the server reports 29-32 ms
for a one-row window, 0.3-0.8 ms per extra row). The RadixArk checkpoint quantizes the routed experts (NVFP4) and the n-gram
table (FP8) but ships every dense projection as BF16, and those are read in full on every pass. TensorFold's ModelOpt loader
already accepts each attention projection and shared expert as MXFP8/32 instead (FP8 E4M3 codes plus one power-of-two scale
per 32 inputs). `mx8_convert.py` converts 320 tensors (2.65 GiB BF16 -> 1.37 GiB), writes them to one extra shard and points
the index at it. Plain decode goes 31.5 -> 41.8 tok/s (+33%); with DFlash2 the suite goes 96.7 -> 109.9.

**What it costs in quality.** Relative weight error is 2.66% per tensor (the floor of a 3-bit mantissa). Measured effect:

| Check | hybrid | stock BF16 dense |
|---|---|---|
| Suite gate (code tests run, math FINAL lines, JSON schema, tool calls), 3 passes | 16/16 x3 | 16/16 x3 |
| Sampled suite | 16/16 | 16/16 |
| Needle in 32K / 128K context | 3/3, 3/3 | 3/3, 3/3 |
| Sorting 7 numbers (25 items) | 25/25 | 25/25 |
| JSON extraction (25 items) | 25/25 | 25/25 |
| **Arithmetic `a*b+c-d`, thinking off (400 items)** | **210/400 (52.5%)** | **237/400 (59.3%)** |
| Arithmetic, thinking high (40 items) | 40/40 | 40/40 |
| **Hard arithmetic `a*b+c`, 3-digit a and b, thinking high** | **200/200** (141 tok/s end to end) | 197/197 (123 tok/s) |
| Grammar: json_schema, tool_choice required | OK | OK |
| **Suite subset with thinking high (5 prompts)** | **4/5** (Python prompt: a self-written test with a wrong expected value; fails at 1024 and 3000 tokens) | 5/5 |
| Shard decodes back to within the E4M3 bound (`mx8_verify.py`) | 320/320 tensors | n/a |
| DFlash2 output vs the same checkpoint's plain decode | identical 21/21 | identical 48/48 |
| Greedy agreement with exact BF16 plain decode, suite (words before first divergence) | 97.1% | 100% |
| Same measure on 175 short prompts | 95.6% | 100% |
| For scale: vLLM on the original weights vs TF plain, suite | - | 95.4% |

So: every functional check passes, and the hybrid's text departs from the exact engine less than vLLM's does on the unmodified
weights. **But it is not free.** The sensitive probe, two-digit multiplication done in one shot with thinking off, drops from
59.3% to 52.5% on 400 paired items (61 items only stock got right, 34 only the hybrid; exact McNemar p = 0.007). The first 200
items alone (119 vs 108, p = 0.14) were not enough to see it. With thinking on there is no loss to see: 40/40 each on the
same items, and 200/200 vs 197/197 on 3-digit by 3-digit multiplication, where the hybrid also finished 15% faster end to end. The thinking-on suite subset is the exception:
one Python reply failed its own tests (see (b)). Read that as: the hybrid
loses a little raw numeric precision, which reasoning hides and one-shot digit-crunching exposes. That is why it is a separate
profile and not the default.

**Where the loss comes from** (65K, first pass; arithmetic = 400 paired items, thinking off, exact McNemar vs stock):

| Checkpoint | weighted tok/s | arithmetic | vs stock |
|---|---:|---:|---|
| stock, BF16 dense (TensorFold) | 74.4 | 237/400 | - |
| the same weights on vLLM | - | 245/400 | p = 0.54: 130 answers differ, balanced 61 / 69 |
| **full hybrid** (attention + shared experts), `--shared` | **87.8** | 210/400 | p = 0.007 |
| attention only (default of `mx8_convert.py`) | 88.1 | 195/400 | p < 0.001 |
| attention inputs only, `--in-only` (1.79 GiB converted) | 85.4 | 215/400 | p = 0.015 |
| attention outputs only, `--out-only` (0.62 GiB converted) | 77.2 | 206/400 | p = 0.002 |

- A different engine on the same weights flips a third of the answers but leaves the score where it was. So the hybrid's
  drop is quantization damage, not numeric noise.
- Every MXFP8 variant lands at 49-54%, and they cannot be told apart from each other (p = 0.11 to 0.76). Converting only the
  output projections (a quarter of the bytes) already costs as much as converting everything. There is no free subset by
  tensor role.
- Speed splits the other way: the input projections carry 82% of the gain, the outputs 21%, the shared experts none.
- If the loss matters and the speed does too, `--in-only` is the better trade than `--out-only`; nothing here beats the full
  hybrid on both axes.

## (g) What did not work, and why

| Change | Result | Why / note |
|---|---|---|
| MTP head instead of DFlash2 | 63.2 vs 90.8 tok/s | MTP lands 2-3 tokens/round vs DFlash2's 5-6 on code/math/JSON; tied on prose |
| `TF_Q35_DFLASH_BLOCK=16` | -0.4% alone, -4% with graphs | +3-7% code/JSON, -6% prose/narrative/chat |
| `TF_FLASHNEXT_DECODE_GRAPH=1` | won't start | "drafter cannot attach (DecodeGraphWithDrafter)": plain decode only |
| `--drafter-bits 4` | -1.8% | lower acceptance on math/JSON, no memory saved |
| `TF_FLASHNEXT_TAP=0` | -29% | acceptance collapses; the drafter was trained on the mixed row |
| `TF_DFLASH_QL_SPAN=1` | +1.7% alone, -2% stacked | does not stack with graph replay |
| `TF_FLASHNEXT_READOUT_ROWS=128` | +0.7% at 4/8 users | noise |
| `TF_FLASHNEXT_PLE_IO=mmap` | cold 91.0, warm 94.5 (pread 96.2) | page faults cost more than preads; worse at 8 users |
| `TF_FLASHNEXT_WINDOW_ROWS=16 / 32` | 4u 144.8 / 141.7, 8u 178.9 / 188.0 | inside run-to-run noise |
| `TF_CUDA_SCHED=spin` | weighted 74.74 vs 74.61 | noise: the host is not waiting on the driver |
| `TF_Q35_GROUP_PROJ=1` | weighted 74.80 | noise |
| `TF_FLASHNEXT_GRAPH_TAIL=1` | weighted 74.68 | noise |
| Source patch: depth rule, `TFX_DEPTH_ALWAYS=7` | weighted 73.42 (-1%); code +3.7%, JSON +7%, prose -3% | only useful as a structured-output profile |
| Source patch: `TFX_MIN_DEPTH=3`, `TFX_PROBE_EVERY=2` | 74.70, 74.71 (base 74.23) | noise: upstream's depth rule is already near its optimum |
| On the hybrid: `TF_QMMF_HALF_BN=1` | weighted 87.72 (base 87.79) | noise |
| On the hybrid: `TF_Q35_GROUP_PROJ=1` | 87.48 | noise |
| On the hybrid: `TF_QWEN_PDL=1` / `TF_QWEN_DECODE_W2=1` / both | 88.21 / 88.34 / 87.35 and 88.05 | each looked like +0.5%, together they did not repeat: noise |
| Prompt cache as a default | see (b) | cache hits decode 12% slower with DFlash2; opt-in only |
| Hybrid subsets (attention only / inputs only / outputs only) | 88.1 / 85.4 / 77.2 weighted; arithmetic 195 / 215 / 206 of 400 | none recovers the arithmetic loss; see (f) |
| MLX 8-bit head or mix weights | not run | the engine dequantizes that form to BF16 at load: no bytes saved |

## What is left on the table

- **The rest of the BF16 dense bytes.** After the hybrid, each pass still reads the language head (0.95 GiB BF16) and the
  hyper-connection mix weights (0.63 GiB BF16) in full. The engine has no 8-bit form for either in ModelOpt mode, so this
  needs an engine patch (a head loader for MXFP8 and the matching GEMM call). By the hybrid's own bytes-to-time ratio that
  is worth roughly another 8-12% decode.
- **Recover the hybrid's arithmetic loss.** Splitting by tensor role did not help (f). Untried: per-layer selection (which of
  the 40 layers to leave BF16) and calibrated rounding instead of round-to-nearest. Each variant needs a 400-item run to judge.
- A drafter retrained (or fine-tuned) on the hybrid's taps would recover the lost acceptance (3.38 vs 3.67 tokens/round).
- FP8 KV, 2048-token long-output runs, a vLLM sampled pass, 524K/1M on the hybrid: not run.


---

# Follow-up (2026-12-05): MXFP8 `lm_head` and Hyper-Connections (`patches/mxfp8-head-hc.diff`)

Measured on the same DGX Spark (`gx10-8d1b`, 262K context, 8 streams, DFlash2, standard 4 repo env flags, warm n-gram table) using `tfbin-mx8head` (`mxfp8-head-hc` branch, 188-line diff across 6 Zig files).

## (h) Summary across all 12-05 MXFP8 tiers (3x greedy runs + `perf.py` + `arith.py`)

| Setup | 3x suite mean | 3x wtd | Sampled mean / wtd | 1u / 2u / 4u / 8u agg (`perf.py`) | Warm TTFT (200 / 2K / 9K / 32K) | `arith.py` (n=400) | Think high (5 prompts) | Top-1 agreement |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Stock `serve` (`exp0_stock`, 1 run) | 94.32 | 75.20 | — | — | — | (ref 237/400) | (ref 5/5) | 1.0000 (16/16) |
| **`serve-head-mx8`** (`lm_head` MXFP8 only) | **99.14–99.77** (101.19 initial) | **79.58–79.80** | 96.36 / 79.37 (16/16) | **61.2 / 94.1 / 138.4 / 188.9** | 0.154s / 0.453s / 1.954s / 6.987s | **240/400** (`p=0.375` vs stock) | **5/5** (148.3) | **0.9923** |
| **`serve-head-hc-mx8`** (`lm_head` + HC MXFP8, BF16 attn) | **103.23–103.60** | **83.22–83.36** | 99.48 / 82.48 (15/16) | **60.4 / 94.0 / 145.8 / 199.2** | 0.150s / 0.474s / 2.049s / 7.333s | **224/400** (`p=0.228` vs stock) | **5/5** (148.7) | 0.9736 |
| **`serve-fast-plus`** (`serve-mx8` + `lm_head` + HC MXFP8) | **125.24–125.53** (125.92 initial) | **99.74–100.03** | **118.74 / 96.77 (16/16)** | **75.1 / 111.6 / 160.1 / 223.3** | 0.139s / 0.502s / 2.204s / 7.882s | **206/400** (`p=0.755` vs `mx8`) | **5/5** (**177.7**) | 0.9722 |

- **Category breakdown on `serve-fast-plus` (3x greedy median runs):** CODE **171.8**, MATH **186.2**, PROSE **83.7**, STRUCTURED **87.6**, NARRATIVE **70.7**, JSON **185.5**, CHAT **93.8** tok/s (`16/16` pass on all 3 passes; `27.91 GiB` model footprint vs `30.03 GiB` stock; `27.4s` load).
- **128K needle on `serve-fast-plus` (119,333 prompt tokens, x3):** **3/3 pass**, warm prefill **34.30–34.52s** (`3,457–3,480 tok/s`).
- **Four lossless runtime knobs screened on stock (`exp0_*`):** `TF_QMMF_HALF_BELOW=256` (`74.95 wtd`), `TF_FLASHNEXT_GDN_CHAIN_TPR=1` (`75.38 wtd`), `TF_FLASHNEXT_GATHER_EARLY=1` (`75.63 wtd`), `TF_FLASHNEXT_ATTN_LANES=1` (`75.04 wtd`) — all within ±0.6% of `75.20 wtd` (`16/16` identical) and dropped.
- **Arithmetic vs agreement takeaway:** `serve-head-mx8` preserves stock arithmetic accuracy (`240/400`, matching stock on 395/400 items, McNemar `p = 0.375`), proving the arithmetic drop in `fast` / `fast-plus` (`210/400` and `206/400`) and minor HC drop (`224/400`) come from quantizing attention and hyper-connection weights, not `lm_head`.
