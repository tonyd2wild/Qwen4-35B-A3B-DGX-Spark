# Qwen 4 35B-A3B on One DGX Spark: FP8 and NVFP4 on vLLM, SGLang and TensorFold + DFlash2

**Update, 2026-12-05: new `fast-plus` (125.5 tok/s) and `head` (~100 tok/s, stock arithmetic) profiles.** Adding [`tensorfold/patches/mxfp8-head-hc.diff`](tensorfold/patches/mxfp8-head-hc.diff) (188 lines across 6 Zig files) lets TensorFold load `lm_head` and hyper-connection mix weights in MXFP8:
- **`PROFILE=fast-plus`: 125.5 tok/s** mean (**100.0** weighted) over the 16-prompt suite (code 171.8, math 186.2, JSON 185.5, prose 83.7), **78.2 tok/s** single-stream / **166.4** at 4 streams on `ab_bench.py`, **5/5** thinking-on (`code_py` fixed, 177.7 tok/s), **3/3** at 128K needle. Running live on Spark 5 (`qwen4-tensorfold.service`).
- **`PROFILE=head`: 99.5–101.2 tok/s** mean (**79.7** weighted) by quantizing **only `lm_head`** (+0.49 GiB), preserving one-shot arithmetic (**240/400** vs stock **237/400**, `p = 0.375`), `5/5` thinking-on, and `0.9923` top-1 agreement.

**Update, 2026-12-04: the default is now TensorFold.** RadixArk's NVFP4 checkpoint with the DFlash2 drafter on the [TensorFold](https://github.com/ashhart/TensorFold) engine, built from [keys' recipe](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) and tuned here:
- **Lossless profile: 96.7 tok/s** mean over a 16-prompt suite (code 128, math 144, JSON 157, prose 59), against 52.3 for vLLM NVFP4 and 90.8 for the recipe as published. Greedy output is byte-identical to plain decode.
- **Fast profile (`PROFILE=fast`): 109.6 tok/s** on a 320-tensor MXFP8 dense hybrid checkpoint (no engine patch). It changes the weights and costs accuracy on one-shot arithmetic, so it is opt-in.
- It does not take images and it rejects `presence_penalty`; vLLM NVFP4 stays the pick for those. See [TensorFold NVFP4 + DFlash2](#tensorfold-nvfp4--dflash2-the-default).

The day-0 write-up, which the rest of this page still is:

Qwen's own FP8 checkpoint, [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (Apache-2.0, text + image, ~60.2 GB in 33 shards), served from **one NVIDIA DGX Spark (GB10)** with the day-0 vLLM image `vllm/vllm-openai:qwen4`. Day-0: we had it up and benchmarked on 2026-12-03, 9:34 to 10:35 PM ET, about an hour after the Qwen 4 release. Nothing is patched or requantized: stock image, stock weights, plus the handful of flags the Spark forces (FP8 KV, MTP=1, a safe memory budget, and where the n-gram table lives).

**There are two versions: a SPEED version and a CONTEXT version.** They are the same model, image and flags, except for where the model's 20.5 GB n-gram ("Engram") table lives. SPEED keeps it in RAM; CONTEXT reads it from the SSD. CONTEXT is **5.3x the KV cache for ~1.5% less speed**, so it is our Spark default.

**Later the same night we added two NVFP4 tiers,** both on RadixArk's NVFP4 checkpoint:
- **vLLM NVFP4 + MTP=1** is the best all-round tier: **48.1 tok/s single stream, 140.9 tok/s at 4 streams**, a 1.79 s cold ~9K-token TTFT, 3.58M KV tokens, and a ~2-minute Docker boot. See [NVFP4 on vLLM](#nvfp4-on-vllm-mtp1).
- **SGLang NVFP4 + DFlash2** edges it on single stream (49.1 tok/s, overlapping run ranges), but it trails at 4 streams (115.6). See [NVFP4 + DFlash2 (SGLang)](#nvfp4--dflash2-sglang).

Most of the gain over FP8 comes from NVFP4, not from the drafter.

Unofficial community recipe, not affiliated with Qwen / Alibaba, vLLM, SGLang, TensorFold or NVIDIA. All numbers below were measured on our DGX Spark. The vLLM and SGLang tiers got speed and function checks only; the TensorFold tier adds a small quality gate (a few hundred graded items, not a benchmark suite).

## Pick a profile

Every tier ran on the same Spark with the same client ([`bench/ab_bench.py`](bench/ab_bench.py)): 512-token outputs, thinking off, 3 single-stream runs, one 4-stream run, and a ~9K-token prompt with the page cache dropped first. The FP8 vLLM A/B ran at util 0.68; `context.sh` defaults to 0.62 (KV and memory at 0.62 are in brackets). vLLM NVFP4 ran at 0.62. The two TensorFold rows ran the same client a day later without `presence_penalty` (TensorFold rejects it).

| Tier | Weights | Runtime | Launch | 1 / 4 streams, tok/s | ~9K TTFT, cold | KV cache, tokens | Memory low point (MemAvailable) | What it costs |
|---|---|---|---|---|---|---|---|---|
| FP8 vLLM **SPEED** | Qwen FP8, 60.2 GB | `vllm/vllm-openai:qwen4` (Docker) | `./launch/speed.sh` (util 0.68) | 42.79 / 103.6 | 2.315 s | 596,285 | 33 GiB | The n-gram table pins ~33 GiB of the budget: 5.3x less KV than CONTEXT; won't boot at util 0.62 |
| FP8 vLLM **CONTEXT** (recommended FP8) | Qwen FP8, 60.2 GB | `vllm/vllm-openai:qwen4` (Docker) | `./launch/context.sh` (util 0.62) | 42.17 / 102.1 | 2.357 s | 3,145,728 [2,575,287 at 0.62] | 33 GiB [40 GiB at 0.62] | -1.5% decode and +42 ms on a cold ~9K prompt vs SPEED; reads the n-gram table from the SSD every step |
| FP8 + DFlash2 (SGLang) | Qwen FP8 + RadixArk DFlash2 drafter (0.75 GB) | SGLang PR #55182 branch (venv) | `MODEL_DIR=$HOME/qwen4/Qwen4-35B-A3B-FP8 SERVED=qwen4-35b-a3b-fp8 PLE_ARGS= ./launch/sglang_nvfp4_dflash2.sh` | 40.41 / 91.5 | 2.445 s | 385,472 (bf16 KV) | 12 GiB (a 47 GB download was running at the same time) | Slower than vLLM FP8 + MTP=1 at 1 and 4 streams; ~13 min first boot; 6.7x less KV than CONTEXT at 0.62 |
| NVFP4 + DFlash2 (SGLang) | RadixArk NVFP4, 46.9 GB + DFlash2 drafter (0.75 GB) | SGLang PR #55182 branch (venv) | `./launch/sglang_nvfp4_dflash2.sh` (mem 0.65) | **49.10 / 115.6** | **2.151 s** | 858,816 (bf16 KV) | 32 GiB | Quantized experts (no accuracy evals run); one unverified vision miss; unmerged PR branch; 9-13 min first boot; 3x less KV than CONTEXT at 0.62 |
| **vLLM NVFP4 + MTP=1 (CONTEXT), best TTFT and KV, takes images** | RadixArk NVFP4, 46.9 GB | `vllm/vllm-openai:qwen4` (Docker) | `./launch/vllm_nvfp4.sh` (util 0.62) | 48.06 / **140.9** | **1.793 s** | **3,577,711** (fp8 KV) | 40 GiB | Quantized experts (no accuracy evals run); vaguer vision answer than FP8 (one run); ~2% behind SGLang + DFlash2 on single stream |
| **TensorFold NVFP4 + DFlash2, lossless (DEFAULT, fastest lossless)** | RadixArk NVFP4, 46.9 GB + DFlash2 drafter (0.75 GB) | TensorFold `c05d9ff3` + keys' recipe patches (source build) | `./launch/tensorfold.sh` | **59.73 / 146.6** | 2.050 s | 8 streams x 262,144 (fixed per stream) | 79 GiB | No image input; HTTP 400 on `presence_penalty` / `frequency_penalty`; one-time source build (Zig 0.17, ~8 min); 4 streams is a tie with vLLM NVFP4 (130-147 across runs); cold ~9K TTFT 0.26 s behind vLLM |
| **TensorFold MXFP8 hybrid + DFlash2, fast (no engine patch)** | RadixArk NVFP4 with 320 dense projections converted to MXFP8 by `tensorfold/mx8_convert.py` (+1.4 GB shard) + DFlash2 drafter | same engine | `PROFILE=fast ./launch/tensorfold.sh` | **71.58 / 151.2** | 2.208 s | 8 streams x 262,144 (fixed per stream) | 80 GiB | Everything in the row above, plus: the weights change (2.7% relative error on the converted tensors); one-shot arithmetic with thinking off drops from 237/400 to 210/400; one of 5 thinking-on suite prompts failed; prefill 7% slower |
| **TensorFold MXFP8 fast-plus + DFlash2 (`fast-plus`, FASTEST)** | RadixArk NVFP4 with all 563 dense projections (attn + shared + `lm_head` + HC) converted to MXFP8 (`+2.2 GB` shard) + DFlash2 | TensorFold + `patches/mxfp8-head-hc.diff` | `PROFILE=fast-plus ./launch/tensorfold.sh` | **78.22 / 166.4** | 2.341 s | 8 streams x 262,144 (fixed per stream) | 84 GiB | Requires 188-line `mxfp8-head-hc.diff` engine rebuild; weights change (2.8% worst relative error); one-shot no-thinking arithmetic 206/400 (`p=0.755` vs `fast`); thinking-on 5/5 passed (177.7 tok/s); 128K needle 3/3 |

![CONTEXT mode: 5.3x the KV cache at the same memory budget](charts/context_ram_vs_ssd.png)

If you're an agent reading this for someone:
- **Default lossless pick: TensorFold NVFP4 + DFlash2 (`./launch/tensorfold.sh`).** Fastest bit-identical single-stream decode here, a tie with vLLM at 4 streams, ready in ~30 seconds. Needs a one-time source build (~8 min).
- **Fastest overall (`125.5` suite mean / `78.2` 1u / `166.4` 4u on `ab_bench.py`): `PROFILE=fast-plus ./launch/tensorfold.sh` with [`tensorfold/patches/mxfp8-head-hc.diff`](tensorfold/patches/mxfp8-head-hc.diff).** Passes 16/16 greedy & sampled, 5/5 thinking-on, and 3/3 128K needle, at the same no-thinking one-shot arithmetic trade-off (`206/400`) as `fast`.
- **Near-lossless boost (`~100` suite mean, stock arithmetic `240/400`): `PROFILE=head ./launch/tensorfold.sh` with `mx8_convert.py --head-only`.** Quantizes only `lm_head`.
- **`PROFILE=fast ./launch/tensorfold.sh`** needs no engine patch (`320` tensors, `109.6` suite mean).
- **Use vLLM NVFP4 (`./launch/vllm_nvfp4.sh`) instead if they send images, if their client sends `presence_penalty` or `frequency_penalty`, or if they want a Docker pull with no build.** TensorFold does not take images and answers HTTP 400 to a non-zero penalty. vLLM NVFP4 also has the best cold TTFT and the most KV.
- If they want Qwen's own unmodified weights, use FP8 CONTEXT (`./launch/context.sh`).
- SGLang + DFlash2 is no longer the fastest at anything here.
- On FP8, SPEED vs CONTEXT is a ~1.5% gap, so CONTEXT is the right answer almost every time.

## TensorFold NVFP4 + DFlash2 (the default)

Added 2026-12-04, one day after the rest of this repo. Same Spark, same RadixArk NVFP4 checkpoint and DFlash2 drafter as the SGLang tier, served by [TensorFold](https://github.com/ashhart/TensorFold), a native CUDA engine. The engine build is [keys' recipe](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (TensorFold at `c05d9ff3` plus four patches that add the 35B shape and wire in the drafter). What this repo adds on top is a tuned config, a converter for a faster checkpoint, and the measurements. There are two profiles:

- **`PROFILE=lossless` (default).** RadixArk's weights untouched, four engine knobs on. Greedy output is byte-identical to TensorFold's own plain decode (48 of 48 replies over three passes).
- **`PROFILE=head`.** Quantizes only `lm_head.weight` to MXFP8 (`--head-only`, 0.95 GiB -> 0.49 GiB; requires [`tensorfold/patches/mxfp8-head-hc.diff`](tensorfold/patches/mxfp8-head-hc.diff)). Gives **99.5–101.2 tok/s** mean (**79.7** weighted) with **240/400** one-shot arithmetic (no loss vs stock `237/400`, `p = 0.375`), `5/5` thinking-on, and `0.9923` top-1 agreement.
- **`PROFILE=fast`.** The unpatched engine on the 320-tensor **MXFP8 dense hybrid checkpoint** (`--shared`, 2.65 GiB -> 1.37 GiB). **109.6 tok/s** mean (**87.6** weighted). Changes attention weights and drops one-shot arithmetic to `210/400`.
- **`PROFILE=fast-plus` (fastest).** Adds MXFP8 `lm_head` and all 242 `hyper_connection` weights (`--fast-plus`, 563 tensors, 4.23 GiB -> 2.18 GiB; requires `mxfp8-head-hc.diff`). Hits **125.5 tok/s** mean (**100.0** weighted), **75.1 / 223.3 tok/s** at 1 / 8 users (`78.2 / 166.4` on `ab_bench.py`), **5/5** thinking-on (`177.7 tok/s`), and **3/3** at 128K needle.

### Speed

16 frozen prompts ([`tensorfold/prompts/suite.json`](tensorfold/prompts/suite.json)), greedy, thinking off, 262K context, one stream, first pass on a freshly started server (3-run median reported for `head` and `fast-plus`; `fast` initial pass `109.6` / 3x up to `109.9`). "Total" is all tokens divided by all decode seconds; "mean" is the mean of the per-prompt rates.

| Prompt type | vLLM NVFP4 | keys' recipe (65K) | **TF lossless** | **TF `head`** | **TF `fast`** | **TF `fast-plus`** |
|---|---:|---:|---:|---:|---:|---:|
| Code | 56.4 | 120.0 | 128.3 | 138.8 | 150.4 | **171.8** |
| Math | 55.4 | 132.6 | 143.7 | 145.3 | 164.0 | **186.2** |
| Prose | 49.2 | 55.4 | 58.9 | 63.4 | 69.8 | **83.7** |
| Structured | 50.0 | 63.8 | 67.8 | 74.4 | 76.4 | **87.6** |
| Narrative | 45.7 | 51.0 | 52.8 | 55.1 | 63.6 | **70.7** |
| JSON | 57.2 | 148.2 | 157.2 | 148.1 | 162.7 | **185.5** |
| Chat | 51.9 | 64.4 | 68.4 | 71.1 | 79.9 | **93.8** |
| **Mean, tok/s** | 52.3 | 90.8 | 96.7 | 99.5 | 109.6 | **125.4** |
| **Total, tok/s** | — | 70.6 | 74.4 | 79.6 | 87.6 | **99.9** |

Concurrent users (sampled essay prompts, 512 tokens out, aggregate tok/s, median of 3; [`tensorfold/perf.py`](tensorfold/perf.py)):

| Users | Recipe (65K, 1 run) | **Lossless** | **`head`** | **Fast** | **`fast-plus`** |
|---:|---:|---:|---:|---:|---:|
| 1 | 53.5 | 57.0 | 61.2 | 67.1 | **75.1** |
| 2 | 83.1 | 89.4 | 94.1 | 100.2 | **111.6** |
| 4 | 128.7 | 138.9 | 138.4 | 156.2 | **160.1** |
| 8 | 164.6 | 188.1 | 188.9 | 212.5 | **223.3** |

The tier table at the top uses this repo's own client instead ([`bench/ab_bench.py`](bench/ab_bench.py), run through `launch/tensorfold.sh`), so those rows compare directly with the vLLM and SGLang rows: lossless 59.7 tok/s single stream and 146.6 at 4 streams, fast 71.6 and 151.2, and **`fast-plus` 78.22 and 166.43** (`0.073s` short TTFT, `2.341s` cold ~9K TTFT), against 48.1 and 140.9 for vLLM NVFP4. Raw: [`bench/results/ab_tf_lossless.json`](bench/results/ab_tf_lossless.json), [`bench/results/ab_tf_fast.json`](bench/results/ab_tf_fast.json), [`bench/results/ab_tf_fast_plus.json`](bench/results/ab_tf_fast_plus.json).

More, all in [`tensorfold/RESULTS.md`](tensorfold/RESULTS.md): the TTFT ladder (0.16 s at 246 tokens, 1.95 s at 8.4K, 6.96 s at 30K on lossless), thinking on (143 tok/s lossless, 161 fast), grammar-constrained JSON (143 and 146 tok/s), 524K and 1M context windows, the prompt cache (a follow-up turn on an 8K document starts in 0.115 s instead of 1.94 s), and every knob that did not help.

### What makes it faster

**1. Warm the n-gram table: `TF_FLASHNEXT_TABLE_WARM=1`, +6.3%, lossless.** The model's 19 GiB FP8 n-gram table is not loaded into memory. A host thread reads its rows from disk during decode, so on a freshly started server every new row is an SSD read that stalls the GPU. The knob reads the table into the page cache right after load. First pass 90.5 to 96.1 tok/s, 4 users 132 to 140, 8 users 176 to 187, output byte-identical. It also explains a benchmarking trap: a repeated prompt runs about 6% faster than its first pass, so medians over repeated prompts overstate a cold server.

**2. Three smaller knobs, all lossless.** `TF_DFLASH_GRAPH=1` (CUDA-graph replay of the drafter's passes, +1.5%), `TF_Q35_DFLASH_ABSORB_BATCH=1` (+3% at 4 users, +6% at 8), `TF_FLASHNEXT_CHUNK_SOLO=16384` (3% lower TTFT on 9K to 32K prompts).

**3. The MXFP8 dense hybrid checkpoint (`PROFILE=fast`): +13% mean, +18% total, +33% plain decode, no engine patch.** GB10 is memory-bandwidth bound, and a decode pass costs about what its bytes cost to read. The NVFP4 checkpoint quantizes the routed experts and the n-gram table but ships every dense projection as BF16, and those are read in full on every pass. TensorFold's loader already accepts attention projections and shared experts as MXFP8 (FP8 E4M3 codes with one power-of-two scale per 32 inputs). The converter rewrites 320 tensors (2.65 GiB to 1.37 GiB) into one extra shard; the original shards are symlinked and nothing else changes. [`tensorfold/mx8_verify.py`](tensorfold/mx8_verify.py) decodes the new shard independently and checks every tensor against the BF16 original (320 of 320, worst relative error 2.8%).

**4. MXFP8 `lm_head` and hyper-connections (`PROFILE=head` / `PROFILE=fast-plus`): another +14.5% over `fast`.** After the 320-tensor `fast` hybrid, every decode pass still read `lm_head.weight` (0.95 GiB BF16) and the 242 hyper-connection mix weights (0.63 GiB BF16) in full. TensorFold's `qmmf` CUDA kernels already accept `.mxfp8` for both; [`tensorfold/patches/mxfp8-head-hc.diff`](tensorfold/patches/mxfp8-head-hc.diff) (188 lines across 6 Zig files) wires `.f8_e4m3` through the loaders and unpacks `lm_head` on host at startup for DFlash2. Quantizing only `lm_head` (`PROFILE=head`) gives **99.5–101.2 tok/s** with zero arithmetic loss; adding all 563 tensors (`PROFILE=fast-plus`, 4.23 GiB -> 2.18 GiB, verified 563/563) hits **125.5 tok/s mean / 100.0 weighted**.

### Quality: what was checked

The lossless profile changes no weights and its output is byte-identical to plain decode, so its quality is the engine's. The MXFP8 profiles are lossy formats, so each got its own checks:

| Check | Lossless | `head` (`lm_head` only) | `fast` (320 tensors) | `fast-plus` (563 tensors) |
|---|---|---|---|---|
| Suite gate (code tests, math, JSON schema, tools) | 16/16 (x3) | **16/16** (x3 greedy, 16/16 sampled) | 16/16 (x3) | **16/16** (x3 greedy, 16/16 sampled) |
| Needle in a long prompt, 32K and 128K | 6/6 | — | 6/6 | **3/3** at 128K |
| Sorting / JSON extraction, 25 items each | 25/25, 25/25 | — | 25/25, 25/25 | — |
| 3-digit multiplication, thinking on | 197/197 | — | 200/200 | — |
| **One-shot arithmetic, thinking off, 400 paired items** | **237/400** (vLLM: 245) | **240/400** (`p=0.375`, 395/400 matched) | 210/400 (`p=0.007`) | 206/400 (`p=0.755` vs `fast`) |
| **Suite prompts with thinking on, 5 prompts** | 5/5 | **5/5** (148.3 tok/s) | 4/5 (`code_py` failed) | **5/5** (177.7 tok/s) |
| Greedy text agreement with BF16 plain decode, suite | identical | **99.23%** | 97.1% | **97.22%** |

`head` (`--head-only`) keeps stock one-shot arithmetic intact while adding +7% speed; `fast` and `fast-plus` lose ~7 points on one-shot digit arithmetic without thinking. Use `lossless` or `head` for no-thinking numeric work, and run your own evals before trusting any MXFP8 profile.

### Install and launch

TensorFold is built from source (Zig 0.17.0 and CUDA 13 `nvcc`; about 7 to 9 minutes on the Spark). The build script, the four patches and the pinned upstream commit are keys' recipe:

```bash
mkdir -p ~/qwen4 && cd ~/qwen4
git clone https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark
ZIG=/path/to/zig-0.17.0/zig ./keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/scripts/build.sh   # read the patches first; binary lands in bin/

hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/qwen4/Qwen4-35B-A3B-NVFP4      # skip if you have it from the vLLM tier
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/qwen4/Qwen4-35B-A3B-Dflash2

cd ~/qwen4/Qwen4-35B-A3B-DGX-Spark
./launch/tensorfold.sh                       # lossless, http://127.0.0.1:8000/v1, model qwen4-35b-a3b-nvfp4
HOST_IP=<this-box-LAN-or-VPN-ip> ./launch/tensorfold.sh
DRY_RUN=1 ./launch/tensorfold.sh             # print the engine knobs and the exact command

# the fast profile (no engine patch): 320 tensors, 1.4 GB
python3 tensorfold/mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-mx8 --shared
python3 tensorfold/mx8_verify.py  ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-mx8
PROFILE=fast ./launch/tensorfold.sh

# head / fast-plus profiles (apply tensorfold/patches/mxfp8-head-hc.diff and rebuild first; see tensorfold/docs/BUILD.md)
python3 tensorfold/mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-head-mx8 --head-only
python3 tensorfold/mx8_convert.py ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-fast-plus --fast-plus
python3 tensorfold/mx8_verify.py  ~/qwen4/tensorfold/serve ~/qwen4/tensorfold/serve-fast-plus
PROFILE=fast-plus TF_BIN=/path/to/patched/tensorfold-native ./launch/tensorfold.sh

CTX=524288 ./launch/tensorfold.sh            # 5 streams x 524K instead of 8 x 262K
PCACHE=8 ./launch/tensorfold.sh              # 8 GiB prompt cache (read the note below first)
```

- We built everything from source and never ran the recipe's prebuilt binary, so that path is not covered here.
- The launcher makes the folder the engine reads (`~/qwen4/tensorfold/serve`: symlinks to the checkpoint's shards and configs plus its `tokenizer-compat/` files), sets the four knobs, serves on port 8000 under the same model name as the vLLM NVFP4 tier, and starts `launch/memguard.sh` with a 14 GiB kill line (every run here used 14; the lowest MemAvailable in any run was 61 GiB, during a 932K-token prompt).
- **Ready in about 30 seconds.** Poll `curl -s http://127.0.0.1:8000/v1/models`. Stop it with Ctrl-C or SIGTERM; the engine drains and exits.
- **One engine at a time.** The launcher refuses to start if the port is taken or less than 60 GiB of memory is available, which is what you see when vLLM is still running.
- **As a service:** [`launch/qwen4-tensorfold.service`](launch/qwen4-tensorfold.service) is the user unit for this tier. Disable `qwen4-vllm` first; both use port 8000.
- **Prompt cache is off by default.** It makes a follow-up turn on a long shared prefix start in about 0.1 s, but with the drafter on, the reply after a cache hit decodes about 12% slower. Use `PCACHE=8` for long documents, not for short prompts.
- Optional: schema-constrained output (`response_format: json_schema`, `tool_choice: required`) needs the engine's grammar library next to the binary. Build notes: [`tensorfold/docs/BUILD.md`](tensorfold/docs/BUILD.md).

### What TensorFold does not do (use vLLM NVFP4 for these)

- **No image input.** This engine build reports `vision: false`. The vLLM tiers take images.
- **No presence or frequency penalty.** A request with a non-zero `presence_penalty` or `frequency_penalty` gets HTTP 400. The model card's non-thinking sampling includes `presence_penalty 1.5`, so clients that send it must drop it. (`PRESENCE_PENALTY=none` does that for the bench clients here.)
- vLLM NVFP4 still has the fastest cold prefill (1.79 s at 9K tokens) and the largest KV pool (3.58M tokens shared; TensorFold gives each of 8 streams a fixed 262K).
- It is a from-source build of a community recipe at a pinned commit, not a Docker pull.
- Not run on TensorFold: FP8 KV, outputs longer than 2,048 tokens, 524K and 1M windows on the fast profile.

The lab notebook for the whole run is [`tensorfold/LOG.md`](tensorfold/LOG.md); every number has a raw JSON file in [`tensorfold/raw/`](tensorfold/raw).

## TL;DR

| | |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0), served as `qwen4-35b-a3b-fp8` |
| Hardware | 1x DGX Spark: GB10, sm_121, aarch64, 121.6 GiB unified memory |
| Runtime | `vllm/vllm-openai:qwen4` (vLLM `0.1.dev26393+gf247de72b`) |
| Decode, 1 stream | **~42 tok/s** (40.3-43.1 across 11 runs; MTP=1, 512-token outputs, thinking off) |
| Decode, 4 streams | **~102-104 tok/s aggregate** in the A/B runs (all four x4 runs: 101.5-105.9), ~26-27 tok/s per stream |
| Fastest tier (added 12-04, updated 12-05) | **TensorFold NVFP4 + DFlash2: 96.7 tok/s mean lossless, 109.6 `fast`, 125.5 `fast-plus`** (vLLM NVFP4: 52.3). Same `ab_bench.py` client: 59.7 / 146.6 tok/s lossless, 71.6 / 151.2 `fast`, **78.2 / 166.4 `fast-plus`** at 1 / 4 streams. Text only, no penalties. See [TensorFold](#tensorfold-nvfp4--dflash2-the-default) |
| NVFP4 tiers | **vLLM NVFP4 + MTP=1: 48.1 tok/s single, 140.9 aggregate at 4 streams**, 1.79 s cold ~9K TTFT. SGLang NVFP4 + DFlash2: 49.1 / 115.6, 2.15 s (RadixArk NVFP4 weights; see below) |
| TTFT | **0.15-0.25 s** on a short prompt; **~2.3-2.4 s** on a 9.0-9.6K-token prompt (~4K tok/s prefill) |
| Context | **256K** served (`--max-model-len 262144`). KV cache: 2,575,287 tokens at util 0.62, 3,145,728 at util 0.68 (CONTEXT). 1M native, not tested |
| Memory | ~81.6 GiB of 121.6 GiB in use at the final config (util 0.62); MemAvailable never below 40 GiB |
| Vision | **Works** (base64 JPG): right model and colorway on a sneaker photo, plus the patent mudguard, icy sole, hand and shelves. **Caveat: the low vs high cut was wrong or inconsistent** (one run called a Low a "High", another said "Low" and then "high-top") |
| Tool calling | **Works**: `qwen4` parser, `finish_reason: tool_calls`, correct JSON args |
| Thinking | `qwen4` reasoning parser works; `"reasoning_effort": "none"` turns thinking off (0 reasoning tokens) |
| Cold start | weights 34-45 s, engine init ~72 s: **~2m10s to ready** (~1m40s warm) |

## Quick start (vLLM, FP8)

For the default TensorFold tier, see [Install and launch](#install-and-launch) above. This is the day-0 vLLM path:

```bash
# 1) weights: ~60.2 GB, 33 shards (8m49s at ~120 MB/s for us, no HF login needed)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/qwen4/Qwen4-35B-A3B-FP8

# 2) runtime image: 26.7 GB, arm64 manifest
#    tested digest: sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
docker pull vllm/vllm-openai:qwen4

# 3) this repo
git clone https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark ~/qwen4/Qwen4-35B-A3B-DGX-Spark
cd ~/qwen4/Qwen4-35B-A3B-DGX-Spark

# 4) serve (pick one)
./launch/context.sh                         # CONTEXT (recommended), http://127.0.0.1:8000/v1
./launch/speed.sh                           # SPEED
HOST_IP=<this-box-LAN-or-VPN-ip> ./launch/context.sh   # serve other machines
DRY_RUN=1 ./launch/context.sh               # print the exact docker command
```

No venv needed: everything runs in the container. It's ready after about 2 minutes, when the log shows `OpenAI server is ready to accept requests`. The image's Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) never prints uvicorn's `Application startup complete`, so don't wait for that line. Or poll `curl -s http://127.0.0.1:8000/v1/models`. Then:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-fp8",
  "messages": [{"role": "user", "content": "Explain unified memory in two sentences."}],
  "reasoning_effort": "none",
  "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
  "max_tokens": 256
}'
```

Sampling from the model card: thinking `temperature 1.0 / top_p 0.95 / top_k 20`; non-thinking `temperature 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5`.

**Launcher knobs** (env vars; full list at the top of each script): `HOST_IP` (default `127.0.0.1`), `PORT` (8000), `MODEL_DIR` (default `$HOME/qwen4/Qwen4-35B-A3B-FP8`), `SERVED` (default `qwen4-35b-a3b-fp8`), `HF_REPO` (download hint), `GPU_UTIL`, `MAX_LEN`, `MAX_SEQS`, `KV_DTYPE`, `MTP_N`, `MEMGUARD`, `DROP_CACHES`, `EXTRA_ARGS`, `DRY_RUN`. `launch/speed.sh` and `launch/context.sh` are the same `docker run`; `diff` them and only three lines differ (profile name, `GPU_UTIL` default, the Engram flag).

There's no API key by default. Keep `HOST_IP` on localhost, a LAN or a VPN you trust.

**Run it as a service** (survives reboots). The unit runs the CONTEXT launcher, and `launch/memguard.sh` rides along in the same cgroup:

```bash
mkdir -p ~/.config/systemd/user
cp launch/qwen4-vllm.service ~/.config/systemd/user/
cp launch/serve.env.example ~/qwen4/serve.env          # optional: set HOST_IP etc.
systemctl --user daemon-reload && systemctl --user enable --now qwen4-vllm
sudo loginctl enable-linger "$USER"                     # start at boot without logging in
journalctl --user -u qwen4-vllm -f
```

**Memory guard.** Both launchers drop the page cache before boot and start `launch/memguard.sh`. It drops the cache again if MemFree falls under 6 GiB, and runs `docker kill` on the server if MemAvailable falls under 10 GiB (see Gotchas 1 and 7). Dropping the cache needs passwordless sudo for one command, for example via `sudo visudo -f /etc/sudoers.d/qwen4-dropcaches`:

```
youruser ALL=(root) NOPASSWD: /usr/bin/tee /proc/sys/vm/drop_caches
```

Without that rule, the kill guard still works and the cache drops are skipped with a note.

## SPEED vs CONTEXT: n-gram table in RAM vs read from SSD

Both runs used the same args except the Engram flag: `--gpu-memory-utilization 0.68`, 256K, MTP=1, fp8 KV, max-num-seqs 8.
Caches were dropped before each boot. "Cold" 8K means `sync; echo 3 > /proc/sys/vm/drop_caches` right before the request.
Each long prompt starts with a unique nonce, so prefix caching can't help. Raw JSON: [`bench/results/ab_speed.json`](bench/results/ab_speed.json), [`bench/results/ab_context.json`](bench/results/ab_context.json).

![SPEED vs CONTEXT: decode, 4-stream aggregate and cold ~9K TTFT](charts/speed_ram_vs_ssd.png)

| Metric | SPEED = table in RAM (default `cpu_offload`) | CONTEXT = table on SSD (`--engram-config '{"disk_offload":true}'`) |
|---|---|---|
| vLLM consumed (weights + non-torch) | 73.27 GiB | 40.71 GiB |
| **KV cache at boot** | 7.84 GiB = **596,285 tokens** (2.27x concurrency at 256K) | 40.4 GiB = **3,145,728 tokens** (12.0x at 256K) |
| Single-stream decode (3 runs, 512 out) | **42.79 tok/s** (43.10 / 42.66 / 42.61) | 42.17 tok/s (42.40 / 42.05 / 42.06), -1.4% |
| 4 concurrent, aggregate | **103.6 tok/s** (26.4-27.1 each) | 102.1 tok/s (26.0-26.6 each), -1.5% |
| TTFT short prompt (median of 3) | 0.218 s | 0.175 s (noise level) |
| TTFT ~9K-token prompt, **cold** (caches dropped) | **2.315 s** | 2.357 s (+42 ms) |
| TTFT ~9K-token prompt, warm (2 runs) | 2.276 / 2.308 s | 2.334 / 2.337 s |
| System memory low point | MemAvailable 33 GiB (~88.6 GiB in use; 32 GiB of it Shmem) | MemAvailable 33 GiB (~88.6 GiB in use; Shmem ~0) |
| Boots at util 0.62? | **No** (KV 0.6-2.5 GiB, can't fit even 32K) | Yes (33.4 GiB KV, 2.56M tokens) |

**Verdict:**
- Reading the n-gram table from the SSD costs about **1.5% decode and ~40 ms on an ~9K-token prompt, even cold**.
- In exchange, at the same memory budget, CONTEXT gets **5.3x the KV cache** (3.1M vs 0.6M tokens).
- It's also the only mode that boots at a safe utilization.
- On a Spark, CONTEXT mode is the right default; SPEED mode buys almost nothing.
- The speeds are measured. The ~33 GiB table cost comes from vLLM's own accounting (73.27 - 40.71 GiB).
- **Unverified:** 3,145,728 is exactly 3 x 2^20. It may be a block-count cap rather than everything the 40.4 GiB could hold.

This is the same SPEED/CONTEXT split as our [Qwen3.8-Flash-Next on DGX Spark](https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark) repo. The difference: that one needed our own patch to keep the table on disk. For Qwen 4, vLLM's day-0 image ships it as `--engram-config '{"disk_offload":true}'`.

## MTP sweep: the recipe's MTP=3 is wrong for GB10

CONTEXT mode, util 0.62; quick bench = 2-3 single + 1 x4 run. Raw JSON: `bench/results/bench_mtp{0,1,3}_*.json`, `bench_final_mtp1_len256k.json`.

| MTP drafts | 1 stream tok/s | 4 streams aggregate tok/s | Mean acceptance length |
|---|---|---|---|
| 0 (off) | 30.6 | 88.8 | n/a |
| **1 (chosen)** | **~41-43** | **~101-106** | 1.71-1.73 (pos-1 accept ~0.71-0.73) |
| 3 (vLLM recipe default; 64K ctx) | 35.0 (34.6 / 35.9 / 35.0) | 81.5 | 1.9-2.3 (per-position ~0.70 / 0.34 / ~0.1) |

![MTP sweep: off vs MTP=1 vs MTP=3](charts/mtp_sweep.png)

The official Qwen 4 recipe in vLLM's recipes repo uses `num_speculative_tokens: 3`, and on GB10 that's the wrong setting. The Spark is bandwidth-bound, so each extra draft token costs a lot of verify time, and drafts 2-3 rarely land. **MTP=1 is about +38% single-stream over no MTP** (+37% on the median of all five MTP=1 runs, +39% quick run against quick run). MTP=3 is slower than MTP=1 on both counts, and at 4 streams it even *loses* to no MTP at all. (MTP=2 was not tested.)

## NVFP4 on vLLM (MTP=1)

The same day-0 vLLM image and the same CONTEXT flags as the FP8 tier (util 0.62, fp8 KV, MTP=1, n-gram table on the SSD, 256K), pointed at [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4). No patches. vLLM reads the ModelOpt `MIXED_PRECISION` config and runs the 40 routed-expert layers on `FlashInferExperts [w=nvfp4, a=nvfp4]`.

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/qwen4/Qwen4-35B-A3B-NVFP4
./launch/vllm_nvfp4.sh      # = MODEL_DIR=~/qwen4/Qwen4-35B-A3B-NVFP4 SERVED=qwen4-35b-a3b-nvfp4 ./launch/context.sh
```

Raw JSON: [`bench/results/ab_vllm_nvfp4_mtp1.json`](bench/results/ab_vllm_nvfp4_mtp1.json) (A/B client) and [`bench/results/bench_vllm_nvfp4_full.json`](bench/results/bench_vllm_nvfp4_full.json) (full bench).

| Metric | vLLM FP8 + MTP=1 (CONTEXT, util 0.68) | **vLLM NVFP4 + MTP=1 (CONTEXT, util 0.62)** | SGLang NVFP4 + DFlash2 (mem 0.65) |
|---|---|---|---|
| Single-stream decode (3 runs, 512 out) | 42.17 tok/s | **48.06** (48.12 / 48.42 / 47.65); full bench 48.41 / 49.14 / 48.18 | **49.10** (48.23 / 49.68 / 49.40) |
| 4 concurrent, aggregate | 102.1 tok/s | **140.9** (35.7-37.2 each); full bench 144.4 | 115.6 |
| TTFT short prompt (median of 3) | 0.175 s | **0.109 s** | 0.116 s |
| TTFT ~9K-token prompt, cold | 2.357 s | **1.793 s** | 2.151 s |
| TTFT ~9K-token prompt, warm (2 runs) | 2.334 / 2.337 s | **1.757 / 1.791 s** | 2.074 / 2.129 s |
| Draft acceptance length | MTP=1: 1.71-1.73 | MTP=1: 1.70 (1.65-1.82) | DFlash2: 2.09 |
| KV cache | 3,145,728 tokens | **3,577,711 tokens** (46.1 GiB, 13.6x concurrency at 256K) | 858,816 tokens |
| Weights / consumed | 40.71 GiB consumed | 24.8 GiB weights, 27.4 GiB consumed | 45.15 GB + drafter 1.31 GB |
| System memory low point | MemAvailable 33 GiB | 40 GiB | 32 GiB |
| Boot to ready | ~2m10s | **~1m50s** | 8m45s |
| Tool call (`get_weather`) | correct | correct, `finish_reason: tool_calls` | correct |
| Thinking on, "17*23?" | `391` | `391` | not run |

- vLLM NVFP4 needs 24.8 GiB for weights vs ~37 GiB for FP8, so at the same util 0.62 the KV pool grows from 2.58M to 3.58M tokens.
- Single-stream decode is a near-tie with SGLang + DFlash2: the run ranges overlap (47.65-49.14 vs 48.23-49.68). At 4 streams vLLM is +22%, and TTFT is lower everywhere.

## NVFP4 + DFlash2 (SGLang)

The fastest single-stream tier on release night; the [TensorFold tier](#tensorfold-nvfp4--dflash2-the-default) has since passed it with the same two checkpoints. It uses two community checkpoints from [RadixArk](https://huggingface.co/RadixArk) on SGLang's Qwen 4 day-0 branch:

- **Target:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), Apache-2.0. NVIDIA Model Optimizer (ModelOpt) quantization: the routed experts are NVFP4 W4A4, the n-gram (PLE) table is FP8, and everything else stays BF16. 46.9 GB in 11 shards (Qwen's FP8 is 60.2 GB).
- **Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 0.75 GB, a 5-layer `DFlash2DraftModel`. Its card lists no license, so this repo only links to it. Download it from the card.

### Install (SGLang PR branch in a venv)

Qwen 4 support in SGLang is [PR #55182](https://github.com/sgl-project/sglang/pull/55182), "Qwen4 day-0 support". It was still open when we tested (head `b69214f35`).

```bash
mkdir -p ~/qwen4 && cd ~/qwen4
git clone --depth 1 https://github.com/sgl-project/sglang.git sglang-src
git -C sglang-src fetch --depth 1 origin pull/55182/head:qwen4
git -C sglang-src checkout qwen4
uv venv --python 3.12 venv
. venv/bin/activate
SGLANG_BUILD_RUST_EXTS=none uv pip install -e sglang-src/python
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/qwen4/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/qwen4/Qwen4-35B-A3B-Dflash2
cd ~/qwen4/Qwen4-35B-A3B-DGX-Spark && ./launch/sglang_nvfp4_dflash2.sh   # 127.0.0.1:8000; HOST_IP=... to expose
```

- `SGLANG_BUILD_RUST_EXTS=none` skips the Rust extensions. Without it, the install wants `cargo`, which a stock Spark doesn't have.
- The install resolved torch 2.14.1+cu130, flashinfer 0.7.4, sglang-kernel 0.4.11, transformers 5.19.0 and triton 3.8.0.
- **The first boot takes 9-13 min:** the weight load takes 200-230 s, then JIT compiles and CUDA-graph capture. FP8 took ~13 min; NVFP4 took 8m45s. It's ready when the log shows `The server is fired up and ready to roll!`.
- **Why not the Docker image?** `lmsysorg/sglang:qwen4` has arm64, but it's 16.1 GB compressed. Our disk was 97% full (~35 GB free) next to the weights, so we used a venv.
- DFlash2 flags, as on the drafter's card: `--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification`.
- The launcher runs `launch/memguard.sh` next to the server. Because SGLang runs on the host, the guard is set to kill the server's processes instead of a container (`KILL_CMD`).

### Results (same client as the vLLM A/B)

Raw JSON: [`bench/results/ab_sgl_fp8_dflash2.json`](bench/results/ab_sgl_fp8_dflash2.json), [`bench/results/ab_sgl_nvfp4_dflash2.json`](bench/results/ab_sgl_nvfp4_dflash2.json).

| Metric | vLLM FP8 + MTP=1 (CONTEXT, util 0.68) | SGLang FP8 + DFlash2 (mem 0.65) | **SGLang NVFP4 + DFlash2 (mem 0.65)** |
|---|---|---|---|
| Single-stream decode (3 runs, 512 out) | 42.17 tok/s | 40.41 (41.10 / 39.84 / 40.28) | **49.10** (48.23 / 49.68 / 49.40) |
| 4 concurrent, aggregate | 102.1 tok/s | 91.5 (23.5-26.0 each) | **115.6** (29.2-30.4 each) |
| TTFT short prompt (median of 3) | 0.175 s | 0.153 s | **0.116 s** |
| TTFT ~9K-token prompt, cold | 2.357 s | 2.445 s | **2.151 s** |
| TTFT ~9K-token prompt, warm (2 runs) | 2.334 / 2.337 s | 1.954 / 1.942 s | 2.074 / 2.129 s |
| Draft acceptance length | MTP=1: 1.71-1.73 | 2.15 | 2.09 (1.68-2.70 per log line) |
| KV cache | 3,145,728 tokens (fp8) | 385,472 tokens (bf16) | 858,816 tokens (bf16) |
| Weights in memory | 40.71 GiB consumed (vLLM's accounting) | 58.90 GB + drafter 1.42 GB | 45.15 GB + drafter 1.31 GB |
| System memory low point | MemAvailable 33 GiB | 12 GiB (download running at the same time) | 32 GiB |
| Boot to ready | ~2m10s | ~13 min | 8m45s |
| Tool call (`get_weather`) | correct | not run | correct, `finish_reason: tool_calls` |

**Honest notes:**

- **The speedup comes mainly from NVFP4, not DFlash2.**
  - On the same SGLang + DFlash2 stack, NVFP4 beats FP8 by +21% single stream and +26% at 4 streams.
  - With FP8 weights, SGLang + DFlash2 was slightly *slower* than vLLM + MTP=1 (40.4 vs 42.2 single, 91.5 vs 102.1 at 4 streams).
  - vLLM NVFP4 with plain MTP=1 (acceptance length 1.70) gets 48.1 single and 140.9 at 4 streams with no drafter at all.
  - The Spark is memory-bandwidth bound, and NVFP4 experts move far fewer bytes per token.
- **DFlash2's acceptance length was ~2.1 on our prompts, vs 4.35 on the drafter's card.** The card's 4.354 is pooled over SpecForge benchmark prompts (HumanEval, AIME and others): thinking on, temperature 1.0, concurrency 64, on GB300. Ours was a prose essay prompt: thinking off, temperature 0.7 with presence penalty 1.5. Expect less than the card's AL on chat-style prose.
- **One vision miss (unverified):** on our Air Jordan 11 Low test photo, the NVFP4 + DFlash2 run called it an "Air Jordan 13". vLLM FP8 got the model and colorway right.
  - vLLM NVFP4, on the same photo, only said "an Air Jordan retro model" with a blue patent mudguard, and called it high-top.
  - That's one run per tier. The checkpoint keeps the vision encoder in BF16, and we don't know whether the vaguer answers come from the NVFP4 language-model weights, the image path or sampling.
- SGLang's target KV cache was bf16 (its default). An fp8 KV cache might roughly double the pool; not tested.
- **No accuracy evals.** NVFP4 changes the expert weights. RadixArk's card has their evals; we only checked speed and function.

## Benchmarks at the final config (CONTEXT, util 0.62, MTP=1, 256K)

Client: stdlib Python streaming against `/v1/chat/completions` ([`bench/bench_qwen4.py`](bench/bench_qwen4.py), [`bench/ab_bench.py`](bench/ab_bench.py)).
Prompt: "write a 1500-word essay on GPU history", `max_tokens 512`, thinking off (`reasoning_effort: "none"`), non-thinking sampling.
Decode tok/s = (completion_tokens - 1) / (last token time - first token time). Raw: [`bench/results/bench_final_mtp1_len256k.json`](bench/results/bench_final_mtp1_len256k.json).

| Test | Result |
|---|---|
| Single stream, 512 out | 42.21 / 40.70 / 40.27 tok/s (earlier quick run: 43.07 / 41.94) |
| 4 concurrent, 512 out each | 101.5 tok/s aggregate (25.7-26.5 each); quick run 105.9 |
| TTFT, 62-token prompt | 0.15-0.19 s |
| TTFT, 9,639-token prompt | 2.38 s |
| Thinking on (`high`), "17*23?" | `391`, correct; reasoning parsed into `reasoning` (the model judged it simple: 12 chars) |
| Plain chat | Coherent. (Sampled answers about "DGX Spark" vary; one run said it didn't know the product.) |
| Vision (988x988 JPG, base64, 1,002 prompt tokens, TTFT 0.49-0.52 s) | Run 1: "Air Jordan 11 Retro **High** OG 'University Blue'... white upper, university blue patent leather, icy blue outsole...". Run 2: "resembling an Air Jordan 11 **Low**", then "high-top sneaker". The shoe was a Low. Model and colorway right, **cut wrong or inconsistent** |
| Tool call (`get_weather`, "Atlanta in fahrenheit") | `get_weather({"city": "Atlanta", "unit": "f"})`, `finish_reason: tool_calls` |
| Memory | vLLM: 40.4 GiB weights + non-torch, 1.6 GiB activations, 33.4 GiB KV (2,575,287 tokens; 9.8x concurrency at 256K). System: MemAvailable low of 40 GiB, so **~81.6 GiB of 121.6 GiB in use** |

Reproduce: `python3 bench/bench_qwen4.py http://127.0.0.1:8000 qwen4-35b-a3b-fp8 [photo.jpg]`. The base URL has no `/v1`; `QUICK=1` runs the short sweep; `PRESENCE_PENALTY=none` drops the presence penalty (needed for TensorFold). For the A/B: `python3 bench/ab_bench.py http://127.0.0.1:8000 qwen4-35b-a3b-fp8 "CONTEXT util0.68"`. Our vision test photo isn't included; use any JPG.

| Result file | Config |
|---|---|
| `bench_final_mtp1_len256k.json` | CONTEXT, util 0.62, MTP=1, 256K: full bench (chat, thinking, 3x single, x4, ~9.6K TTFT, vision, tool call) |
| `bench_mtp1_len256k.json` | same config, quick run |
| `bench_mtp0_len256k.json` | same, MTP off, quick run |
| `bench_mtp3_len64k.json` | CONTEXT, util 0.62, MTP=3, 64K context, full bench |
| `ab_speed.json`, `ab_context.json` | SPEED vs CONTEXT A/B, util 0.68, MTP=1, 256K |
| `ab_sgl_fp8_dflash2.json`, `ab_sgl_nvfp4_dflash2.json` | SGLang + DFlash2, mem 0.65, 256K: FP8 and NVFP4 targets |
| `memguard_low_sgl_fp8.txt`, `memguard_low_sgl_nvfp4.txt` | memory low points for the two SGLang runs |
| `ab_vllm_nvfp4_mtp1.json`, `bench_vllm_nvfp4_full.json`, `memguard_low_vllm_nvfp4.txt` | vLLM NVFP4, CONTEXT, util 0.62, MTP=1, 256K: A/B client, full bench (chat, thinking, vision, tool call), memory low point |
| `ab_tf_lossless.json`, `ab_tf_fast.json`, `bench_tf_lossless_full.json`, `bench_tf_fast_full.json`, `memguard_low_tf_*.txt` | TensorFold tier through `launch/tensorfold.sh`, 262K, `PRESENCE_PENALTY=none`: A/B client and full bench (chat, thinking, tool call) for both profiles, memory low points |
| `memguard_low_speed.txt`, `memguard_low_context.txt` | lowest MemFree / MemAvailable memguard saw during each A/B boot and bench |

## Exact versions (as tested)

| Item | Value |
|---|---|
| Box | NVIDIA DGX Spark: GB10, sm_121, aarch64, 121.6 GiB unified memory |
| Driver | 580.178.04 (CUDA 13.0 driver) |
| OS | Ubuntu 24.04.5, kernel 7.0.0-1025-nvidia |
| Docker | 29.6.2. GPU passthrough via CDI (`/var/run/cdi/nvidia.yaml`), so `--gpus all` works with no nvidia runtime listed |
| Image | `vllm/vllm-openai:qwen4`, digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (26.7 GB) |
| In the image | vLLM `0.1.dev26393+gf247de72b`, torch 2.14.0+cu132, transformers 5.24.1, flashinfer 0.7.6, Python 3.14 |
| Download | `hf` CLI: huggingface_hub 1.33.0 + hf-xet 1.8.0 |
| Weights | `Qwen/Qwen4-35B-A3B-FP8`, 33 shards, 60,165,780,266 bytes |
| TensorFold tier | TensorFold 1.3.8 at `c05d9ff3` + the 4 patches of keys' recipe (recipe commit `439809d`), Zig 0.17.0, built with `-Dsm=121 -Dflashnext-shape=a3b`; grammar library from XGrammar v0.2.8 |

**Why the Docker image?** Qwen4 MoE support in vLLM (`vllm-project/vllm#71659`, "[Model] Add Qwen4 MoE") was still **open** on release night. The official recipe (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`, merged in #71737) says `pip: false` and points to `vllm/vllm-openai:qwen4`. That image has an arm64 manifest. It's built for sm_80/90/100/110/120; the sm_120 kernels run on GB10's sm_121, and flashinfer JIT-compiles `sm121a` CuTe-DSL GDN kernels at first start. vLLM serves this checkpoint through its `Qwen4ExpForConditionalGeneration` implementation (the Qwen3.8-Flash-Next code path). An older vLLM 0.30.0 venv we had only knew `Qwen4Exp*` and Qwen3.5/3Next, not `Qwen4MoeForConditionalGeneration`.

**Changes from the official vLLM recipe**, all forced by the Spark:

| Official recipe (B300 etc.) | This repo (one DGX Spark) | Why |
|---|---|---|
| `--kv-cache-dtype nvfp4` + `--attention-config.indexer_kv_dtype fp8` | `--kv-cache-dtype fp8` | NVFP4 QSA on SM12x needs the `flashinfer.experimental.cake_qsa_nvfp4` **sources**. Stock flashinfer wheels strip `csrc/`, and the installer (`tools/install_cake_qsa_nvfp4.py`) isn't in the image |
| n-gram (PLE/"Engram") table pinned in host RAM (default) | `--engram-config '{"disk_offload":true}'` (CONTEXT) | On unified memory the 20.5 GB table costs **~33 GiB** of the vLLM budget, which leaves almost no KV. See the A/B |
| `num_speculative_tokens: 3` | `1` | MTP=3 is *slower* on GB10. See the MTP sweep |
| `--max-model-len auto` | `262144` | Explicit cap; auto is untested here |
| (no util set) | `--gpu-memory-utilization 0.62` (CONTEXT) / `0.68` (SPEED), `--max-num-seqs 8` | Leaves ~40 GiB for the OS on unified memory |

Other flags as served: `--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --disable-flashinfer-autotune --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`, `--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'`, env `VLLM_USE_RUST_FRONTEND=1 HF_HUB_OFFLINE=1`.

## Gotchas

1. **GB10 doesn't OOM-kill, it freezes.** `--gpu-memory-utilization 0.75` with the default RAM-resident n-gram table hard-froze our Spark about 30 s into startup. It took a power cycle, twice.
   - During the weight load, MemFree drops to ~5 GiB while MemAvailable still says 30-40 GiB, because the rest is page cache. GB10 reclaims that cache too slowly when GPU allocations need it.
   - Fixes: drop caches before boot, keep util at **~0.62-0.68**, run the memguard. The launchers do all three.
2. **On unified memory, the n-gram ("Engram/PLE") table counts against `gpu-memory-utilization`.** At 0.62 with the default `cpu_offload`, KV got 0.6-2.5 GiB and the engine refused to start even at 32K:
   `ValueError: To serve at least one request with the model's max seq len (32768), (0.99 GiB KV cache is needed, ... available KV cache memory (0.62 GiB)`.
   `--engram-config '{"disk_offload":true}'` fixes it (33.3 GiB KV at the same util). It's the vLLM equivalent of SGLang's Spark flag `--ple-offload-backend file`.
3. **NVFP4 KV (the recipe default) fails on SM12x** without extra flashinfer kernel sources: `RuntimeError: QSA NVFP4 on SM12x requires cake_qsa_nvfp4 kernel sources`. Use `--kv-cache-dtype fp8`. The model was QAT'd for NVFP4 KV, so fp8 is the higher-precision option; no quality concern.
4. **MTP=3 is slower than MTP=1 on GB10** (see the sweep).
5. Turning thinking off: the vLLM recipe uses **`"reasoning_effort": "none"`** (a top-level OpenAI param; verified). The HF card says `"off"` via `chat_template_kwargs` (not tested).
6. The tokenizer is a custom tiktoken one, so `--trust-remote-code` is required. vLLM warns "Using a slow tokenizer"; that's harmless.
7. **Page cache from the weight load nearly empties MemFree right when KV is allocated**, even at 0.62.
   - Lows: MemFree 2.9 GiB at 0.62 and 1.5 GiB at 0.68, while MemAvailable read 33-41 GiB.
   - memguard dropped caches each time, and every boot went through. Keep memguard (or `drop_caches`) in the start path.
8. **Disk space.** You need ~60.2 GB of weights plus the 26.7 GB image; our 916 GB NVMe sat at 97% full (~35 GB free) afterwards. Keep more than 10 GB free (the launchers warn). In CONTEXT mode the n-gram table is read from the SSD every step, so keep the weights on the local NVMe, not on a network share or USB drive.
9. Identity quirk: we asked it to repeat a sentence naming our box and "Qwen 4". It answered "I am Qwen, not '...' or 'Qwen 4'...". Don't use exact-echo prompts as health checks.
10. **TensorFold answers HTTP 400 to `presence_penalty` or `frequency_penalty`** (anything but 0), and this build takes no images. The model card's non-thinking sampling has `presence_penalty 1.5`, so a client configured from the card fails until that line is removed.
11. **A freshly started TensorFold server is about 6% slower on the first pass of each prompt** unless `TF_FLASHNEXT_TABLE_WARM=1` is set (`launch/tensorfold.sh` sets it): the n-gram table rows come off the SSD during decode. Compare first pass with first pass when you benchmark.
12. Shell trap if you write your own launcher: `SPEC="${SPEC:-{"json":...}}"` silently appends a `}`. Single quotes inside `ssh '...'` also strip the JSON quotes. Keep the JSON in arrays, as the launchers here do, and copy scripts over instead of inlining them through ssh.

## Not tested

- 1M context (`--max-model-len 1048576`). The KV pool should hold it (2.5-3.1M tokens), but it was never started.
- Video input; `reasoning_effort` `xhigh` / `low`; long multi-turn tool use.
- NVFP4 KV via `cake_qsa_nvfp4` (needs the flashinfer sources plus a JIT build).
- vLLM NVFP4 at util 0.68, in SPEED mode (table in RAM), or with MTP=2.
- SGLang: fp8 KV cache, no drafter, DFlash2 block sizes other than 8, the `lmsysorg/sglang:qwen4` Docker image.
- MTP=2.
- `--max-model-len auto`; the HF card's `chat_template_kwargs` thinking switch.
- TensorFold: the recipe's prebuilt binary (we only ran our own source build), FP8 KV, outputs longer than 2,048 tokens, 524K and 1M windows on the fast profile, more than one Spark, long multi-turn tool use.
- **Accuracy and quality evals: none run on the vLLM and SGLang tiers**, where every number is a speed or function check. The TensorFold tier has the small quality gate described in its section, and nothing larger.

## Repo layout

```
launch/context.sh         CONTEXT profile (recommended): docker run, table on SSD, util 0.62
launch/speed.sh           SPEED profile: same docker run, table in RAM, util 0.68
launch/vllm_nvfp4.sh      NVFP4 tier on vLLM: context.sh with the RadixArk NVFP4 checkpoint (MODEL_DIR / SERVED defaults)
launch/sglang_nvfp4_dflash2.sh  NVFP4 + DFlash2 tier on SGLang (PR #55182 venv), memguard attached
launch/tensorfold.sh      TensorFold tier (the default): PROFILE=lossless, head, fast, or fast-plus, four engine knobs, memguard at 14 GiB
launch/memguard.sh        GB10 freeze guard (drop caches at MemFree < 6 GiB, kill at MemAvailable < 10 GiB; KILL_BELOW_KB to change)
launch/qwen4-vllm.service systemd user unit template (CONTEXT)
launch/qwen4-tensorfold.service  systemd user unit template (TensorFold)
launch/serve.env.example  optional env file for the vLLM unit
launch/tensorfold.env.example  optional env file for the TensorFold unit
bench/bench_qwen4.py      TTFT, decode 1 and 4 streams, long prompt, vision, tool call (stdlib only)
bench/ab_bench.py         SPEED vs CONTEXT A/B (short TTFT, 3x single, x4, cold + warm ~9K TTFT)
bench/results/            raw JSON from every run quoted above
charts/*.png              the three charts (1600x900), built from bench/results by charts/make_charts.py
tensorfold/               the TensorFold speed run, as run on the Spark:
  mx8_convert.py            makes MXFP8 dense checkpoints (--shared, --head-only, --fast-plus; torch + safetensors)
  mx8_verify.py             independent decode-and-compare check of that checkpoint
  RESULTS.md, LOG.md        full result tables and the lab notebook (every experiment, kept or not)
  docs/BUILD.md             engine build, grammar library, mxfp8-head-hc patch build, checkpoint formats
  run_suite.py, perf.py, quality.py, arith*.py, ...   the harness (16 frozen prompts in prompts/, quality gate, sweeps)
  raw/, logs/               one JSON file per run, the sweep tables
  best/, tf.sh, guard.sh    the launch scripts as run (serve_best.sh, serve_fast.sh, serve_head.sh, serve_fast_plus.sh)
  patches/depth-tune.diff   optional 13-line engine patch (three env knobs on the draft-depth rule; tested, not needed)
  patches/mxfp8-head-hc.diff  188-line engine patch adding MXFP8 lm_head + hyper-connection support (PROFILE=head, fast-plus)
```

## Credits

Thank you to everyone whose work this builds on:

- **Qwen team (Alibaba Cloud)** for Qwen 4, the FP8 release we serve, [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (Apache-2.0), and the sampling settings on its model card.
- **vLLM project** ([vllm-project/vllm](https://github.com/vllm-project/vllm)) for the day-0 `vllm/vllm-openai:qwen4` image (with arm64), the model support in [#71659](https://github.com/vllm-project/vllm/pull/71659), and the built-in Engram `disk_offload` path. Apache-2.0.
- **Thien Tran** for the vLLM Qwen 4 recipe ([recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, [PR #71737](https://github.com/vllm-project/vllm/pull/71737)) that our launchers start from.
- **FlashInfer** ([flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)) for the kernels that JIT-compile for sm_121 at first start and the NVFP4 expert kernels (`FlashInferExperts`) in the vLLM NVFP4 tier.
- **[RadixArk](https://huggingface.co/RadixArk)** for the NVFP4 checkpoint, [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (Apache-2.0), and the DFlash2 drafter, [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (no license on its card; linked, not redistributed).
- **NVIDIA Model Optimizer** ([NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer)), which RadixArk used (v0.48.0) to make the NVFP4 checkpoint; vLLM and SGLang load its ModelOpt config as-is.
- **DFlash** by Jian Chen, Yesheng Liang and Zhijian Liu ([paper](https://arxiv.org/abs/2602.06036), [z-lab/dflash](https://github.com/z-lab/dflash)) and **DFlash 2** by Inco AI ([blog](https://inco.ai/blog/dflash2/)): the block-drafting method the drafter is built on.
- **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang)) for Qwen 4 day-0 support in [PR #55182](https://github.com/sgl-project/sglang/pull/55182) by Qiaolin Yu and co-authors, which runs both SGLang tiers, and DFlash speculative decoding.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0): the native CUDA engine behind the default tier, including the MXFP8 dense loader and the tuning knobs our config turns on.
- **keys** ([@u1tra_instinct](https://x.com/u1tra_instinct)) for the [TensorFold Qwen 4 35B-A3B recipe](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) (Apache-2.0): the four patches that add the 35B shape and the DFlash2 drafter to TensorFold, and the build and serve scripts our launcher starts from. The TensorFold tier here is tuning on top of that work.
- **XGrammar** ([mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar)) for the grammar library behind schema-constrained output on TensorFold.
- **SGLang cookbook** ([Qwen4-35B-A3B](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)) for documenting GB10 settings for this model (`--mem-fraction-static 0.60`, `--ple-offload-backend file`, the SGLang counterpart of the Engram disk offload used here).

## License

The scripts and docs in this repo are MIT ([LICENSE](LICENSE)). No model weights are included. Qwen's FP8 weights are Apache-2.0 (see the [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)). RadixArk's NVFP4 checkpoint is an Apache-2.0 derivative. The DFlash2 drafter's card lists no license, so we only link to it. No TensorFold binary or source is included: `tensorfold/patches/depth-tune.diff` (13 lines) and `tensorfold/patches/mxfp8-head-hc.diff` (188 lines) are patches against TensorFold (Apache-2.0), and the engine itself comes from upstream plus keys' recipe (Apache-2.0).

By [@tonyd2wild](https://x.com/tonyd2wild) / Tech2Wild.
