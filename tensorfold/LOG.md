# TF speed run log, Qwen 4 35B-A3B NVFP4, Spark 5 (12-04)

Suite: prompts/suite.json (16 prompts, 8 types x 2; sha 69a51401...), frozen 18:42 UTC. Thinking OFF (reasoning_effort none).
max_tokens 512 (1024 for MATH and CODE so the answer/tests complete). Screening runs = 1 run per prompt after a thrown-away warm-up.
Decode = (completion_tokens-1)/(last-first token time), client side. tpr = TF server tokens per round. Gate = greedy vs TF plain (compare.py).
Rust: no rustc on the box, so code_rs is checked for a closed block, the function and 6+ tests (shape only).

## 18:42 R0 vLLM reference (qwen4-vllm, NVFP4 MTP1 262K), greedy
Mean decode 52.3 tok/s (14 prompts, tool calls excluded: vLLM sends them as one chunk). Gate 16/16 (code_rs regated after fixing the check). raw/suite_vllm_greedy.json

## 18:47 R1 TF plain 65K (--no-drafts), greedy = quality reference
Mean 31.48 tok/s, 16/16 pass. load 22.3 s, 8 streams x 1.51 GiB at 65K, model 23.55 GiB.

## 18:51 E1 TF DFlash2 65K (recipe default: block 8, causal, taps 5 layers, 3200 ring rows)
Greedy mean 90.78 tok/s, 16/16 pass, IDENTICAL to TF plain 16/16 (lossless). Sampled 89.93, 15/16 (struct_plan wrote 9 table lines, wants 10; sampled variance).
Per type greedy dec/tpr: CODE 120.0/4.90 MATH 132.6/5.35 PROSE 55.4/2.06 STRUCT 63.8/2.50 NARR 51.0/1.85 JSON 148.2/5.95 CHAT 64.4/2.56.
KEEP as baseline. min MemAvailable 90 GiB.

## 18:54 E2 TF MTP head 65K (default drafts 6 / greedy 8)
Greedy 63.22 tok/s 16/16, identical 16/16. Sampled 63.85 16/16. CODE 76.1 MATH 71.3 PROSE 54.8 STRUCT 58.5 NARR 49.4 JSON 76.5 CHAT 56.0.
DFlash2 beats MTP on every type (by 1-4% on prose/narrative, 1.6-1.9x on code/math/JSON). REVERT (DFlash2 stays default).

## 18:58 E3 TF_Q35_DFLASH_BLOCK=16 (draft block 16 vs 8), greedy
Mean 90.46 tok/s (-0.4% vs E1 90.78), 16/16, identical 16/16. CODE 123.2 (+3%) JSON 158.6 (+7%, tpr 6.67) but PROSE 51.8 (-6%) NARR 47.6 (-7%) CHAT 60.3 (-6%).
REVERT as default (wins only on code/JSON; a per-type note for RESULTS).

## 19:00 E4 TF_DFLASH_GRAPH=1 (replay DFlash2 holds and live absorbs from CUDA graphs), greedy
Mean 92.89 tok/s (+2.3%), 16/16, identical to TF plain 16/16. Gains on every type but narrative (flat): CODE 123.8 MATH 135.5 JSON 154.2 CHAT 65.6.
KEEP.

## 19:03 E5 TF_FLASHNEXT_DECODE_GRAPH=1
Server refuses to start: "the drafter ... cannot attach to this model (DecodeGraphWithDrafter)". Plain-decode-only feature. REVERT (not usable with DFlash2).

## 19:09 E6 --drafter-bits 4
Mean 89.16 (-1.8% vs E1), 16/16, identical 16/16. Model still 24.92 GiB (no memory gain). REVERT.

## 19:11 E7 TF_FLASHNEXT_TAP=0 (drafter taps = mean of the 4 streams instead of the mixed read-out row)
Mean 64.18 (-29%), tpr drops 4.9 -> 3.1 on code. Lossless but much slower. REVERT.

## 19:13 E8 TF_DFLASH_QL_SPAN=1 (ModelOpt NVFP4 head drafts over the DFlash2 spans)
Mean 92.35 (+1.7% vs E1), 16/16, identical 16/16. tpr up on math/JSON (5.60 / 6.36). Candidate: test stacked with E4.

## 19:15 E9 TF_Q35_DFLASH_BLOCK=16 + TF_DFLASH_GRAPH=1
Mean 89.22 (-4% vs E4 alone). REVERT (block 8 stays).

## 19:17 E10 TF_DFLASH_GRAPH=1 + TF_DFLASH_QL_SPAN=1
Mean 90.97 (-2.1% vs E4 alone); tpr back to E1 levels, the two do not stack. REVERT QL_SPAN (E4 alone stays best).

## 19:19 P0 perf on E4 (DFlash2 + graphs, 65K), cold TTFT (page cache dropped each), users = GPU essay sampled 512 out
TTFT 245 tok 0.154 s | 1.9K 0.449 s (4.29K tok/s) | 8.5K 2.006 s (4.21K) | 29.9K 7.208 s (4.14K).
Users 1/2/4/8 agg: 53.45 / 83.06 / 128.66 / 164.59 tok/s (per stream 53.9 / 42.7 / 34.6 / 24.7).

## 19:21 E11 TF_FLASHNEXT_CHUNK_SOLO=8192 (prompt passes of 8K rows when no other stream decodes)
TTFT 1.9K 0.454 / 8.5K 1.992 / 29.9K 6.995 s (-3% at 32K). Model+scratch 26.87 GiB (+1.95). Candidate.

## 19:22 E12 TF_FLASHNEXT_CHUNK_SOLO=16384
TTFT 1.9K 0.454 / 8.5K 1.939 (-3.3%) / 29.9K 6.966 s (-3.4%), 4.36K tok/s prefill at 9K. +5.07 GiB scratch. KEEP (memory is plentiful: MemAvailable low 83 GiB).

## 19:22 E13 TF_Q35_DFLASH_ABSORB_BATCH=1 (shared round absorbs as one pass)
Users 2/4/8 agg: 72.91 / 135.1 (+5.0%) / 174.89 (+6.3%). 2 users single-run 72.9 vs 83.1: recheck with 3 runs in the final. KEEP pending recheck.

## 19:23 E14 TF_FLASHNEXT_READOUT_ROWS=128
Users 4/8: 129.57 (+0.7%) / 165.98 (+0.8%), noise. REVERT.

## 19:25 FINAL candidate = DFlash2 + TF_DFLASH_GRAPH=1 + TF_Q35_DFLASH_ABSORB_BATCH=1 + TF_FLASHNEXT_CHUNK_SOLO=16384, 262K
3-run greedy gate, sampled, thinking-on spot pass, full perf (3 runs), needles, then 524K and 1M boots. See below.

## 19:25-19:51 FINAL (DFlash2 + TF_DFLASH_GRAPH=1 + TF_Q35_DFLASH_ABSORB_BATCH=1 + TF_FLASHNEXT_CHUNK_SOLO=16384), 262K
Greedy, 3 runs: mean 97.36 tok/s (+7.3% vs E1), 16/16 on every run, 48/48 byte-identical to TF plain. Sampled 89.53, 16/16. Thinking on (5 prompts) 120.8, 5/5.
TTFT cold 244 / 1.9K / 8.5K / 29.9K / 119K tok: 0.162 / 0.459 / 1.958 / 6.959 / 30.66 s. Users 1/2/4/8 agg (median of 3): 51.7 / 81.0 / 132.5 / 175.1.
E13 recheck: 2 users 81.0 (78.97-84.27) = no real loss; the 72.9 single run was noise. KEEP all three knobs.
Needles: 32K 3/3, 128K 3/3, 233K 1/1 (67.2 s). 524K boots 5 x 13.49 GiB, 466K needle OK (161.6 s). 1M boots 2 x 26.21 GiB, 932K needle OK (463.1 s, 2.0K tok/s).
Lowest MemAvailable all day 61 GiB (during the 1M prompt). Guard never fired.
19:51 best/serve_best.sh smoke test: READY 30.4 s, "391", stop OK.
19:53 TF stopped, qwen4-vllm started, :8000 answered "391".

# Session 2 (21:18 UTC on): breakthroughs + repo. vLLM stopped again at 21:19.

## 21:22 CORRECTION to the FINAL entry above
The 97.36 "3-run median" compared repeats against single first-pass baselines. Per-run means of that file: 92.16, 97.86, 97.55.
Repeats of a prompt are ~6% faster than its first pass at the same tokens per round. Like for like (first pass), the three knobs give
+1.5% decode (92.2 vs 90.8), not +7.3%. Multi-user and TTFT gains were measured like for like and stand.

## 21:23 E15 TF_FLASHNEXT_TABLE_WARM=1 (read the 20 GB n-gram table into the page cache after load)  ** BREAKTHROUGH **
Cause of the 6% repeat effect: the n-gram (PLE) rows are pread from SSD on a host thread during decode; cold rows stall the GPU.
ref (best env, cold table, first pass): mean 90.46 | 4u 132.1 | 8u 175.6 | 9K 1.934 s.
tablewarm: mean 96.13 (+6.3%), 16/16, identical 16/16. Reproduced as wbase: 96.19; 4u 140.4 (+6.2%, ties vLLM 140.9); 8u 187.0 (+6.5%).
Warm-table TTFT is unchanged (9K 1.952 s, 32K 6.936 s): prefill is not bound by the table.
Note: every earlier run today dropped the page cache before the server start, so all of them were cold-table numbers. KEEP.

## 21:26 E16 TF_FLASHNEXT_PLE_IO=mmap (cold table)
Mean 91.00, 4u 128.7, 8u 161.2: no gain over pread, worse at 8 users. REVERT.

## 21:21 B1 libtfgrammar built (xgrammar v0.2.8 @ 9778737, shallow clone in build-grammar/xgrammar; zig build grammar, 3.1 MB .so)
Staged in tfbin/ (same engine binary sha 34fa9f3a + lib/libtfgrammar.so). Tests below.

## 21:33 P1 source patch, branch depth-tune (b8d6a6ebe) in build-grammar/TensorFold: env knobs on the lanes depth rule
TFX_DEPTH_ALWAYS=n (fixed depth), TFX_MIN_DEPTH=n (floor), TFX_PROBE_EVERY=n (probe one deeper every n rounds, upstream 8).
Why: DFlash2's block forward costs the same at any depth and a verify row is ~0.3-0.7 ms on a ~31 ms window, yet the rule
drops depth on an EMA and climbs back one step per 8 rounds (server stats: 26% of rounds held 1 draft). Results below.

## 21:36 E17 warm-table sweep (base = best env + TABLE_WARM, 65K, first pass; wtd = total tokens / total decode seconds)
wbase: mean 96.19 wtd 74.5 | 4u 140.4 | 8u 187.0
TF_FLASHNEXT_PLE_IO=mmap (warm): mean 94.5 wtd 74.67. No gain. REVERT.
TF_FLASHNEXT_WINDOW_ROWS=16: 4u 144.8, 8u 178.9. =32: 4u 141.7, 8u 188.0. Inside run-to-run noise. REVERT (no clear win).

## 21:45 E18 depth-rule sweep on the patched binary (tfbin-depth), warm table, suite only
dbase (patched binary, no knob): wtd 74.23 (same as stock: the patch is inert unless a TFX_ knob is set)
TFX_DEPTH_ALWAYS=7: wtd 73.42 overall; code 133.2 (+3.7%), JSON 169.6 (+7%), prose and narrative -3%.
TFX_MIN_DEPTH=3: wtd 74.70. TFX_PROBE_EVERY=2: wtd 74.71. Both inside noise.
Verdict: upstream's depth rule is already near its optimum on this model. ALWAYS=7 is only worth it as a structured-output
profile (JSON/code heavy traffic). Not in the default config. Patch kept as patches/depth-tune.diff.

## 21:50 A1 where the decode time goes (analysis, no run)
Server log: "a window of one row takes ~29-32 ms, 0.3-0.8 ms a row more": a verify pass is almost all fixed cost.
Checkpoint inventory (inventory.py): n-gram table 19.07 GiB FP8 (only the looked-up rows are read), routed experts 15 GiB NVFP4
(only the routed ones are read), and 5.9 GiB of BF16 dense weights that every pass reads in full: attention projections 2.4 GiB,
lm_head 0.95 GiB, hyper-connection mix weights 0.63 GiB, shared experts 0.23 GiB (+ embed 0.95 GiB, lookup only).
GB10 is memory-bandwidth bound, so bytes per pass = time per pass. The engine (cuda_config.zig, cuda_projection_load.zig) accepts
each attention projection and shared expert either as BF16 (unlisted) or as MXFP8/32 (FP8 E4M3 codes + one UE8M0 scale per 32 inputs).
RadixArk ships them BF16. Converting them halves those bytes with no engine patch.

## 21:53-22:05 F2 finalA: best lossless config at 262K (best env + TABLE_WARM, stock engine + grammar lib), label best2
Suite greedy x3: 96.72 / 97.21 / 96.78 mean, wtd 74.37 / 74.43 / 74.35, 16/16 pass every run, 48/48 identical to TF plain.
(With the warm table the first pass is as fast as the repeats: the 6% first-pass penalty is gone.)
Sampled: 93.05 mean, 16/16.
Users (x3, median): 1 = 57.0, 2 = 89.4, 4 = 138.9, 8 = 188.1 tok/s.
TTFT warm table: 200 = 0.155 s, 2K = 0.453 s, 9K = 1.947 s, 32K = 6.956 s. After a page-cache drop: 9K 1.968 s, 32K 6.974 s.
Grammar (libtfgrammar): response_format json_schema on the two JSON prompts 2/2 valid at 142.6 tok/s (unconstrained 157: grammar
costs ~9%); tool_choice required OK; free-form json_schema OK.
Prompt cache 8 GiB at 65K, 8.4K-token document: follow-up turn TTFT 1.94 s -> 0.115 s (8447 of 8485 tokens cached), repeat 0.07 s.
A different question on the same document inside the SAME user message does not hit (cached 15): the cache restores at message
boundaries. Put the document in its own message to get hits. Cold first request costs the same with or without the cache.
Lowest MemAvailable 79 GiB.

## 21:58 H1 MXFP8 dense hybrid checkpoint (mx8_convert.py)  ** BREAKTHROUGH **
RadixArk NVFP4 experts + FP8 n-gram table untouched; 320 dense projections (30 linear-attention layers: in_proj_qkv/z/a/b + out_proj,
10 full-attention layers: q/k/v/indexer.index_qk + o_proj, 40 shared experts: gate/up/down) converted BF16 -> MXFP8/32.
2.65 GiB BF16 -> 1.37 GiB. 55 s on 2 CPU threads. One extra 1.4 GB shard + new index + config (old shards symlinked, nothing rewritten).
Per-block power-of-two scale picked by MSE between two candidates; relative weight error 2.66% on every tensor (the E4M3 floor).
Loads with the stock engine: model 28.70 GiB (was 29.99).

## 22:05 H2 first hybrid run (65K, best env + TABLE_WARM, first pass), label mx8
mean 110.07 (stock 96.7: +13.8%) | wtd 88.17 (74.4: +18.5%) | code 151.0 (129) | prose 70.0 (58.9) | narrative 64.4 (52.9) | JSON 162.9 (157)
4 users 134.5 (138.9, noise) | 8 users 215.3 (188.1: +14.5%) | TTFT 9K 2.083 s (1.947: 7% slower) | 32K 7.475 s (6.956: 7% slower)
Function checks 16/16. Not bit-identical to BF16 (4/16 identical), as expected from a lossy format.
Greedy first-divergence agreement vs TF plain BF16 (diverge.py): 97.1% per word (12 divergences in 418 words).
Calibration: vLLM on the ORIGINAL weights vs TF plain: 95.4% (14 in 301). The hybrid is closer to the exact engine than vLLM is.

## 22:08-22:17 E19 stock-checkpoint knob sweep, warm table, suite only (weighted tok/s; xbase 74.61)
TF_CUDA_SCHED=spin 74.74 | TF_Q35_GROUP_PROJ=1 74.80 | TF_FLASHNEXT_GRAPH_TAIL=1 74.68. All noise (repeatability is ~0.3%). REVERT all.
Sweep cut short there to give the box to the hybrid validation.

## 22:17-22:33 F3 finalB: MXFP8 dense hybrid, full validation (label mx8f, 262K, best env + TABLE_WARM, stock engine + grammar lib)
Suite greedy x3: mean 109.55 / 109.83 / 109.86, weighted 87.57 / 87.77 / 87.75, 16/16 every pass. (Lossless best: 96.7-97.2 / 74.4.)
Per type (pass 0): CODE 150.4, MATH 164.0, PROSE 69.8, STRUCT 76.4, NARR 63.6, JSON 162.7, CHAT 79.9. Tokens/round 3.38 (stock 3.67).
Sampled: 105.79 mean, 16/16 (stock 93.05).
Users x3 median: 1 = 67.1, 2 = 100.2, 4 = 156.2, 8 = 212.5 (stock 57.0 / 89.4 / 138.9 / 188.1; vLLM 4 users 140.9).
TTFT warm: 200 = 0.145 s, 2K = 0.482 s, 9K = 2.080 s, 32K = 7.512 s (stock 0.155 / 0.453 / 1.947 / 6.956: hybrid prefill 7% slower).
Needles: 32K 3/3 (7.6 s), 128K 3/3 (33.3 s).
Grammar: json_schema 2/2 at 146.0 tok/s, tool_choice required OK, free-form json_schema OK.
Hybrid plain decode (no drafter), 7 prompts: 41.78 tok/s (stock plain 31.5: +33%), 7/7 pass.
DFlash2 on the hybrid vs the hybrid's own plain decode: IDENTICAL 21/21. Speculation stays lossless on the hybrid.
Lowest MemAvailable 80 GiB. Model 28.75 GiB, 8 streams x 7.13 GiB.

## 22:17-22:40 Q1 quality of the hybrid vs the stock checkpoint (quality.py, arith.py, diverge.py, mcnemar.py)
Exam (greedy, thinking off): sort 25/25 vs 25/25; JSON extraction 25/25 vs 25/25; arithmetic 13/25 vs 15/25.
Arithmetic x200, thinking off: hybrid 108/200, stock 119/200. Paired: 29 only stock right, 18 only hybrid right, exact McNemar p = 0.144.
Arithmetic x40, thinking high: 40/40 vs 40/40.
First-divergence agreement with exact BF16 plain decode: suite 97.1% per word (12 divergences / 418); 175 short prompts 95.6% (96 / 2155),
79/175 replies identical. Calibration: vLLM on the original weights vs TF plain on the suite: 95.4%.
Verdict: all functional checks pass; a small loss on no-thinking digit arithmetic is likely (not significant at n=200). KEEP as a
separate FAST profile (best/serve_fast.sh), not as the default.

## 22:33-22:57 E20 prompt cache on the hybrid
262K + 8 GiB cache: follow-up turn 2.13 s -> 0.115 s (8454 of 8492 tokens restored), repeat 0.066 s. Boots 8 streams, min avail 78 GiB.
Suite on that server after ~250 requests had populated the cache: 101.84 mean / 81.57 weighted (-7%), same tokens/round, all misses. Not explained.
65K fresh server, cache on: 110.44 / 88.30 (no cost). Same with TF_QWEN_LAZY_SAVE=1: 109.93 / 87.88.
Suite re-run against the populated cache (every prompt a HIT): TTFT 0.05 s on all 16, but tokens/round 2.94 (was 3.43) and
89.32 mean / 77.52 weighted (-12%); JSON 162 -> 99. Reading: a restored state has the target's KV but not the drafter's view of the
prompt, so drafts land worse after a resume. The cache wins on long shared prefixes and loses on short prompts with long replies.
Decision: PCACHE=0 stays the default in both launch scripts; opt in with PCACHE=8.

## 22:39-22:57 E21 knob sweep on the hybrid (65K, suite only, weighted; mbase 87.79)
TF_QMMF_HALF_BN=1 87.72 | TF_Q35_GROUP_PROJ=1 87.48 | TF_QWEN_PDL=1 88.21 | TF_QWEN_DECODE_W2=1 88.34 | PDL + W2 together 87.35, 88.05.
All noise. REVERT all. The hybrid ships with the same four knobs as the lossless config.

## 22:35 A2 why not go further today (read of the engine source, no run)
After the hybrid each pass still reads lm_head (0.95 GiB BF16) and the hyper-connection mix weights (0.63 GiB BF16).
The loaders dispatch on tensor dtype: BF16, MLX 8-bit (dequantized to BF16 at load: no bytes saved), or MLX 4-bit affine.
The DFlash2 init refuses any lm_head that is not BF16 (error.UnsupportedDrafterFormat). An MXFP8 head needs an engine patch
(loader + GEMM call + a BF16 copy for the drafter's rows). Left as the next step; estimated 8-12% decode.

## 22:58 best/serve_best.sh updated (TABLE_WARM + tfbin), best/serve_fast.sh added; smoke test + vLLM restore below

## 22:58-23:01 smoke test of the launch scripts, vLLM restored
best/serve_fast.sh: READY 28.9 s, serves serve-mx8, "391", stop OK. best/serve_best.sh: READY 31.9 s, "391", stop OK.
qwen4-vllm started 22:59, :8000 answered "391" at 23:00:56.

## 23:01-23:14 Q2 arithmetic at n=400 + attention-only hybrid (vLLM stopped 23:02, restored 23:14:19, answered "391")
CORRECTION to Q1's verdict. 400 paired items, greedy, thinking off:
stock 237/400 (59.3%) | full hybrid 210/400 (52.5%) | attention-only hybrid 195/400 (48.8%).
stock vs full hybrid: 61 only stock right, 34 only hybrid right, exact McNemar p = 0.007. The loss is real; n=200 (p = 0.14) could not see it.
stock vs attention-only: 74 / 32, p < 0.001. full vs attention-only: 46 / 31, p = 0.11 (no difference shown).
Attention-only hybrid speed (65K, first pass): mean 108.78, weighted 88.07 (full hybrid 87.79): the shared experts add no speed.
Attention-only suite agreement with BF16 plain: 98.2% (11 divergences / 620 words); gate 16/16.
Verdict: the FAST profile costs about 7 points on one-shot two-digit multiplication with thinking off (40/40 with thinking on).
Both the speed and the damage come from the attention projections. FAST stays a separate, clearly labelled profile.

## 23:15-23:27 Q3 where the hybrid's arithmetic loss comes from (vLLM stopped 23:16, restored 23:26:56, answered "391")
mx8_convert.py gained --in-only (attention input projections: 160 tensors, 1.79 -> 0.92 GiB) and --out-only (40 tensors, 0.62 -> 0.32 GiB).
inputs only:  mean 103.41, weighted 85.39, gate 16/16, suite agreement 97.4%, arithmetic 215/400 (vs stock p = 0.015)
outputs only: mean 96.57,  weighted 77.24, gate 16/16, suite agreement 98.3%, arithmetic 206/400 (vs stock p = 0.002)
Neither differs from the full hybrid's 210/400 (p = 0.69, 0.76). The loss does not localize to inputs or outputs.
Speed does: inputs carry 82% of the gain (85.4 of 74.4 -> 87.8), outputs alone +3.8%.

## 23:27-23:32 Q4 calibration: the same 400 items on vLLM with the original weights
vLLM 245/400. vs TF stock 237/400: 61 only TF right, 69 only vLLM right, p = 0.54. Engine noise flips 130 answers but not the score.
vs full hybrid: 87 / 52, p = 0.004. The hybrid's loss is quantization damage.
Final arithmetic table: vLLM 61.3%, TF stock 59.3%, inputs-only 53.8%, full hybrid 52.5%, outputs-only 51.5%, attention-only 48.8%.

## 23:35 END. TF stopped, qwen4-vllm active, :8000 answering. Local repo ~/tf-speedrun/repo committed, nothing pushed.
Disk 84 GB free (floor 40). Lowest MemAvailable across both sessions 61 GiB; the guard never fired.

## 23:33-23:41 Q5 does the loss show with thinking ON? (vLLM stopped 23:33, restored 23:41:29, answered "391")
arith_hard.py: "a * b + c", 3-digit a and b, 4-digit c, reasoning_effort high, same item order, 150 s budget per checkpoint.
full hybrid 200/200 in 132 s (18,613 tokens, 141 tok/s end to end). stock 197/197 in 150 s (123 tok/s; budget reached at 197).
Zero errors on either. The hybrid's arithmetic cost is confined to one-shot answers with thinking off; with thinking on it is
15% faster end to end and exactly as accurate on this probe.
FINAL STATE 23:42: TF stopped, qwen4-vllm active and answering on :8000.

## 23:43 V1 mx8_verify.py: independent check of the converter's output (CPU only, vLLM up)
Decodes each MXFP8 tensor as the kernels do (E4M3 code * 2^(scale - 127)) and compares with the BF16 original, element by element
against the half-step bound, plus index/config bookkeeping. serve-mx8 320/320, serve-mx8a 200/200, serve-mx8in 160/160,
serve-mx8out 40/40. Worst relative error 0.0279 (the tiny in_proj_a/b rows). All repo scripts pass py_compile / bash -n.

## 23:43-23:48 E22 thinking ON, 5 prompts (code_py, math_shop, math_train, json_order, tool_weather), 65K
(vLLM stopped 23:43:50, restored 23:47:52, answered "391")
hybrid: 161.34 tok/s mean over 4 decoded prompts; 4/5. code_py FAILED: 1024 tokens reached mid-reply (stock needed 757).
lossless: 142.66 tok/s; 5/5.
Speed +13% with thinking on. The one failure is a token-cap truncation after a longer think, on one prompt in one run;
not re-run with a larger cap (out of time). Recorded as is.
FINAL STATE 23:48: TF stopped, qwen4-vllm active and answering on :8000.

## 23:48-23:52 E23 re-run of E22's failure with a 3000-token cap (vLLM stopped 23:48:42, restored 23:51:35, answered "391")
hybrid, thinking high: code_py 1403 tokens, finish=stop, FAILED again; code_rs 632 tokens, pass.
The failing assertion is one the model wrote for itself: merge_intervals([[1,3],[1,3],[-5,-1],[-2,0]]) == [[-5,3]].
The right answer is [[-5,0],[1,3]]. So E22's failure was not just the cap: the hybrid made a real slip under thinking.
CORRECTION to E22's note. Stock with thinking passed the same prompt (5/5). The hybrid passed it 3/3 with thinking off.
FINAL STATE 23:52: TF stopped, qwen4-vllm active and answering on :8000.


---

# Session 3 (2026-12-05): Engine Patch for MXFP8 `lm_head` + Hyper-Connections (`fast-plus`)

## Engine changes (`mxfp8-head-hc` branch -> `patches/mxfp8-head-hc.diff`, built to `tfbin-mx8head`)
- TensorFold's `qmmf` CUDA kernels already handle `.mxfp8` for both `head` and `hyper_connection` (`down` in `.f32`, `up` in `.bf16`), so no new CUDA kernels were written.
- Patched 6 Zig files (`+109 / -3` lines): added `.f8_e4m3` target `lm_head` loading (`cuda_prompt.zig`), `.f8_e4m3` `loadMxfp8Hc` (`cuda_prompt_wt.zig`), and shared host-side MXFP8→BF16 LUT unpacking for DFlash2/MTP draft head packing (`cuda_projection_load.zig`, `cuda_dflash.zig`, `cuda_mtp.zig`, `cuda_mtp_load.zig`).
- Note: a first build hit `MissingTensor` right after layer 40 because `cuda_lanes_load.zig` still initializes `mtp.Head` even when `--drafter` (DFlash2) is active; adding `.f8_e4m3` to `cuda_mtp_load.zig` / `cuda_mtp.zig` resolved it cleanly.
- Verified with `mx8_verify.py`: `serve-head-mx8` `1/1`, `serve-head-hc-mx8` `243/243`, `serve-fast-plus` `563/563` (worst rel err `0.0280`).

## E23: Untested lossless CUDA knobs on stock `serve` (262K, `tfbin-mx8head`)
- `exp0_stock`: mean `94.32`, wtd `75.20`, 16/16 identical to `suite_tfplain_greedy.json`.
- `TF_QMMF_HALF_BELOW=256`: mean `97.00`, wtd `74.95`, 16/16 identical (noise).
- `TF_FLASHNEXT_GDN_CHAIN_TPR=1`: mean `95.26`, wtd `75.38`, 16/16 identical (noise).
- `TF_FLASHNEXT_GATHER_EARLY=1`: mean `95.65`, wtd `75.63`, 16/16 identical (noise).
- `TF_FLASHNEXT_ATTN_LANES=1`: mean `94.04`, wtd `75.04`, 16/16 identical (noise).

## E24: `serve-head-mx8` (`lm_head` MXFP8 ONLY, 0.95 -> 0.49 GiB)
- Initial suite: `101.19` mean / `79.21` wtd (`16/16`), model `29.57 GiB`.
- 3x greedy: `99.14–99.77` mean / `79.58–79.80` wtd (`16/16`), top-1 agreement `0.9923`.
- Sampled: `96.36` mean / `79.37` wtd (`16/16`). `perf.py` 1/2/4/8u: `61.23 / 94.07 / 138.41 / 188.89`.
- Warm TTFT: `0.154s / 0.453s / 1.954s / 6.987s`.
- `arith.py` (n=400, think=none): **`240/400`** (stock `237/400`: 1 only stock right, 4 only head right, `p = 0.375`). Thinking high: **5/5 pass** (`148.26 tok/s`).

## E25: `serve-head-hc-mx8` (`lm_head` + HC MXFP8, BF16 attn+shared, 1.58 -> 0.82 GiB)
- 3x greedy: `103.23–103.60` mean / `83.22–83.36` wtd (`103.46 / 83.48` initial, `16/16`), model `29.19 GiB`, top-1 agreement `0.9736`.
- Sampled: `99.48` mean / `82.48` wtd (`15/16`, `code_py` failed assertion). `perf.py` 1/2/4/8u: `60.37 / 94.01 / 145.82 / 199.22`.
- `arith.py` (n=400, think=none): **`224/400`** (vs stock `p = 0.228`; vs `mx8400` `p = 0.175`). Thinking high: **5/5 pass** (`148.74 tok/s`).

## E26: `serve-fast-plus` (`serve-mx8` + `lm_head` + HC MXFP8, 563 tensors, 4.23 -> 2.18 GiB)
- Initial suite: `125.92` mean / `100.30` wtd (`16/16`), model `27.91 GiB`, load `27.3s`.
- 3x greedy: `125.24–125.53` mean / `99.74–100.03` wtd (`16/16`), CODE `171.8`, MATH `186.2`, PROSE `83.7`, JSON `185.5`, CHAT `93.8`, top-1 agreement `0.9722`.
- Sampled: **`118.74` mean / `96.77` wtd (`16/16`)**. `perf.py` 1/2/4/8u: **`75.12 / 111.59 / 160.14 / 223.33`**.
- Warm TTFT: `0.139s / 0.502s / 2.204s / 7.882s`. 128K needle (119,333 tok): **3/3 pass** (`34.30–34.52s`).
- `arith.py` (n=400, think=none): **`206/400`** (vs stock `p = 0.002`; vs `mx8400` `p = 0.755`). Thinking high: **5/5 pass** (`177.67 tok/s`, `code_py` passed at `171.56 tok/s`).
