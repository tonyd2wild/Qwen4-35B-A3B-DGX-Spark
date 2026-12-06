# TensorFold speed run (2026-12-04): configs, converter, harness, raw results

This folder is the work behind the TensorFold tier in the [top-level README](../README.md). **To serve, use
[`../launch/tensorfold.sh`](../launch/tensorfold.sh)**; the install steps are in the top-level README. Everything here is
kept exactly as it ran on the Spark, so the scripts expect this folder at `~/tf-speedrun` and the model and drafter under
`~/tf-keys/models` (edit the top of `tf.sh` to move them). The engine is [TensorFold](https://github.com/ashhart/TensorFold)
built from [keys' Qwen 4 35B-A3B recipe](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark).

One DGX Spark (GB10, 128 GB unified memory). Qwen 4 35B-A3B, RadixArk NVFP4 checkpoint, DFlash2 drafter, TensorFold built
from source. One change at a time, 16 frozen prompts, every kept change gated on quality, every number reproducible
from the scripts and raw JSON in this repo.

## Results (2026-12-04 & 2026-12-05 follow-up)

| Config | suite mean tok/s | total tok/s (weighted) | 1 user | 4 users | 8 users | output vs plain decode |
|---|---:|---:|---:|---:|---:|---|
| vLLM NVFP4 + MTP (baseline) | 52.3 | - | 48.1 | 140.9 | - | n/a |
| TensorFold recipe as published (DFlash2) | 90.8 | 70.6 | 53.5 | 128.7 | 164.6 | identical |
| **This repo, LOSSLESS** (`launch/tensorfold.sh`) | **96.7-97.2** | **74.4** | **57.0** | **138.9** | **188.1** | **byte-identical, 48/48** |
| **This repo, HEAD** (`PROFILE=head`, `lm_head` MXFP8 only) | **99.5-101.2** | **79.7** | **61.2** | **138.4** | **188.9** | **0.9923 top-1; 240/400 arith (no drop), 5/5 think** |
| **This repo, HEAD+HC** (`lm_head` + HC MXFP8, BF16 attn) | **103.5** | **83.3** | **60.4** | **145.8** | **199.2** | **0.9736 top-1; 224/400 arith (p=0.228), 5/5 think** |
| **This repo, FAST** (`PROFILE=fast`, 320-tensor hybrid) | **109.9** | **87.7** | **67.1** | **156.2** | **212.5** | 0.971 top-1; 210/400 arith (p=0.007), 4/5 think |
| **This repo, FAST-PLUS** (`PROFILE=fast-plus`, 563 tensors) | **125.5-125.9** | **99.9-100.3** | **75.1** | **160.1** | **223.3** | **0.9722 top-1; 206/400 arith, 5/5 think (177.7), 3/3 128K needle** |

Greedy, thinking off, 262K context, 8 streams. Suite = 16 prompts (code, math, prose, structured, narrative, JSON, chat,
tools). User columns are aggregate tok/s on sampled essays, median of 3. Full tables, per-type numbers, TTFT ladder,
context sizes up to 1M and everything that did not work: [RESULTS.md](RESULTS.md). The lab notebook: [LOG.md](LOG.md).

## The two findings

**1. Warm the n-gram table (`TF_FLASHNEXT_TABLE_WARM=1`): +6.3%, lossless.**
The model's 19 GiB FP8 n-gram table is not loaded into memory; its rows are read from disk by a host thread during decode.
On a freshly started server every new row is an SSD read that stalls the GPU, which is why a repeated prompt ran 6% faster
than its first pass. The knob reads the table into the page cache right after load. First pass 90.5 -> 96.1 tok/s, 4 users
132 -> 140, 8 users 176 -> 187, outputs byte-identical. (It also explains a benchmarking trap: medians over repeated
prompts overstate a cold server by 6%.)

**2. MXFP8 dense hybrid checkpoint (`mx8_convert.py`): another +14% mean, +18% total, +33% plain decode. No engine patch.**
The GB10 is memory-bandwidth bound and a decode pass is almost all fixed cost: the bytes it must read. The NVFP4
checkpoint quantizes the routed experts and the n-gram table but ships all dense projections as BF16, and those are read
in full on every pass. TensorFold's loader already accepts attention projections and shared experts as MXFP8 (FP8 E4M3
codes, one power-of-two scale per 32 inputs). The converter rewrites 320 tensors (2.65 GiB -> 1.37 GiB) into one extra
shard in 55 seconds; the original shards are symlinked, nothing else changes.
It is a lossy format, so it is a separate profile with its own quality section in RESULTS.md: suite gate 16/16 three
times, needles 6/6 at 32K and 128K, sorting and JSON extraction 25/25, and its greedy text stays closer to the exact
engine (97.1% agreement) than vLLM's does on the unmodified weights (95.4%). The measured cost: one-shot two-digit
multiplication with thinking off falls from 59.3% to 52.5% (400 paired items, p = 0.007); with thinking on, hard
multiplication is 200/200 on the hybrid and 197/197 on stock.

Smaller kept changes: `TF_DFLASH_GRAPH=1` (+1.5%), `TF_Q35_DFLASH_ABSORB_BATCH=1` (+3% at 4 users, +6% at 8),
`TF_FLASHNEXT_CHUNK_SOLO=16384` (-3% TTFT at 9K-32K). Also measured: prompt cache (follow-up turn TTFT 1.94 s -> 0.115 s),
grammar-constrained JSON (146 tok/s), 524K and 1M context windows.

**3. MXFP8 `lm_head` and hyper-connections (`patches/mxfp8-head-hc.diff`): another +14.5% over FAST (up to 125.5 tok/s mean / 100.0 weighted).**
After the 320-tensor `fast` hybrid, every decode pass still read `lm_head.weight` (0.95 GiB BF16) and the 242 `hyper_connection` mix tensors (0.63 GiB BF16) in full. TensorFold's `qmmf` CUDA kernels already accept `.mxfp8` for both; `patches/mxfp8-head-hc.diff` (188 lines, 6 Zig files) wires `.f8_e4m3` through the loaders and unpacks MXFP8 `lm_head` on host at startup for DFlash2's affine-4 head packing.
- **`mx8_convert.py --head-only`** (`PROFILE=head`, 1 tensor, 0.95 -> 0.49 GiB): **99.5-101.2 mean / 79.7 weighted**, **61.2 tok/s 1 user**, **0.9923 top-1 agreement**, **16/16** greedy & sampled, **5/5** thinking-high, and **240/400** one-shot arithmetic (395/400 matched stock `237/400`, McNemar p = 0.375 — no arithmetic degradation).
- **`mx8_convert.py --fast-plus`** (`PROFILE=fast-plus`, 563 tensors, 4.23 -> 2.18 GiB): **125.5 mean / 100.0 weighted**, **75.1 / 160.1 / 223.3 tok/s** (1/4/8 users), **16/16** greedy & sampled, **5/5** thinking-high (**177.7 tok/s**), **3/3** 128K needle, `206/400` arithmetic (`p = 0.755` vs `fast`'s `210/400`).

## Use it

```
../launch/tensorfold.sh                    # lossless config, OpenAI-compatible API on 127.0.0.1:8000
python3 mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-mx8 --shared       # fast (320 tensors, no patch)
python3 mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-head-mx8 --head-only  # head (1 tensor, needs patch)
python3 mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-fast-plus --fast-plus # fast-plus (563 tensors, needs patch)
python3 mx8_verify.py  ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-fast-plus             # 563/563 tensors verified
PROFILE=fast-plus TF_BIN=~/tf-speedrun/tfbin-mx8head/bin/tensorfold-native ../launch/tensorfold.sh
```

`best/serve_best.sh` and `best/serve_fast.sh` are the same two configs as they ran during the speed run: port 8055, model
id `serve`, through `tf.sh`, which starts `guard.sh`. On unified memory a starved box freezes hard, so the guard drops the
page cache when free memory is low and kills the server below 14 GiB MemAvailable. It never fired in these runs (lowest
point 61 GiB, during a 932K-token prompt). `launch/tensorfold.sh` does the same with `launch/memguard.sh`.

## Reproduce the numbers

```
./tf.sh start mylabel dflash2                              # or: plain | mtp ; TF_* env passes through; serves 127.0.0.1:8055, model id "serve"
python3 run_suite.py http://127.0.0.1:8055 serve mylabel greedy --runs 3     # 16 prompts, quality gate, raw/suite_*.json
python3 compare.py raw/suite_tfplain_greedy.json raw/suite_mylabel_greedy.json    # byte-identity vs plain decode
python3 runs.py mylabel                                    # first pass vs repeats, mean and weighted
python3 perf.py http://127.0.0.1:8055 serve mylabel --users 1,2,4,8 --runs 3 --ttft 200,2000,9000,32000 --needle 32000,128000
python3 quality.py http://127.0.0.1:8055 serve mylabel     # 75 graded items + 100 open prompts; quality.py --cmp A B
python3 diverge.py raw/suite_tfplain_greedy.json raw/suite_mylabel_greedy.json    # first-divergence agreement
./sweep5.sh "label:ENV=V,ENV=V" ...                        # one-line-per-config knob sweep
```

Rules the harness enforces: one server at a time, frozen prompts (sha256 in `prompts/`), a discarded warm-up, page cache
dropped before every server start, thinking off and greedy unless a file name says otherwise.

## What is in here

| Path | What |
|---|---|
| `best/serve_best.sh`, `best/serve_fast.sh`, `best/serve_head.sh`, `best/serve_fast_plus.sh` | the launch configs as run (the maintained launcher is `../launch/tensorfold.sh`) |
| `mx8_convert.py`, `mx8_verify.py`, `inventory.py` | MXFP8 converter (`--shared`, `--head-only`, `--fast-plus`); independent decode-and-compare check; bytes report |
| `tf.sh`, `guard.sh` | launcher and memory guard |
| `run_suite.py`, `perf.py`, `quality.py`, `arith.py`, `pcache.py`, `gram.py` | measurements |
| `compare.py`, `diverge.py`, `runs.py`, `line.py`, `make_tables.py` | analysis |
| `sweep*.sh`, `final*.sh`, `exp.sh` | the exact sweeps and final runs behind RESULTS.md |
| `patches/depth-tune.diff` | optional engine patch: three env knobs on the speculative-depth rule (tested, not needed) |
| `patches/mxfp8-head-hc.diff` | engine patch adding MXFP8 `lm_head` + `hyper_connection` support (enables `PROFILE=head` and `PROFILE=fast-plus`) |
| `raw/`, `logs/` | every raw result (JSON, one file per run) and the sweep tables |
| `docs/BUILD.md` | source build, grammar library, hybrid checkpoint format |

## Honest limits

- One machine, one day, one model. Sampled-user numbers move 3-5% run to run; suite numbers repeat to about 0.5%.
- The FAST profile changes the weights (2.66% relative error on the converted tensors). The checks here are small;
  run your own evals before trusting it.
- The hybrid's prefill is 7% slower (9K-token TTFT 2.08 s vs 1.95 s).
- The FAST profile has a real accuracy cost on one-shot arithmetic with thinking off: 210/400 vs 237/400 (p = 0.007;
  vLLM on the same weights scores 245, so it is the quantization, not engine noise). Converting only the input or only the
  output projections costs the same. With thinking on there is no loss: 200/200 vs 197/197 on 3-digit by 3-digit
  multiplication. Use the LOSSLESS profile for one-shot numeric work without thinking.
- The prompt cache is off by default. It cuts a follow-up turn on an 8K-token document from 2.1 s to 0.1 s, but with DFlash2
  the reply after a cache hit decodes about 12% slower (fewer draft tokens land after a resume). Use it for long shared
  prefixes (`PCACHE=8`), not for short prompts.
- vLLM still has the fastest cold prefill (1.79 s at 9K tokens).
- This engine build takes no images and answers HTTP 400 to a non-zero `presence_penalty` or `frequency_penalty`.
- With thinking on the hybrid passed 4 of 5 suite prompts and the lossless config 5 of 5: the hybrid's Python reply wrote a
  test with a wrong expected value (it failed again with a larger token budget). One prompt, but a real failure.
- Not run: FP8 KV, 2048-token outputs, a sampled vLLM pass, 524K/1M windows on the hybrid.

## Next (implemented 2026-12-05)

The 2026-12-04 "Next" item — moving `lm_head` (0.95 GiB BF16) and the hyper-connection mix weights (0.63 GiB BF16) to MXFP8 —
is now implemented in [`patches/mxfp8-head-hc.diff`](patches/mxfp8-head-hc.diff) and `mx8_convert.py` (`--head-only`, `--fast-plus`).
What remains untried: per-layer sensitivity selection (recovering the attention quantization drop on one-shot no-thinking
arithmetic), fine-tuning DFlash2 on MXFP8 taps, FP8 KV cache, and 524K/1M windows on `fast-plus`.

## Credits

[TensorFold](https://github.com/ashhart/TensorFold) (the engine) and
[keys' Qwen 4 35B-A3B recipe](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (the engine patches and
the DFlash2 drafter wiring) are other people's work; this folder adds configs, a converter, a harness and measurements on
top. Model: Qwen 4 35B-A3B, NVFP4 quantization and DFlash2 drafter by RadixArk. Full credits: [top-level README](../README.md#credits).
