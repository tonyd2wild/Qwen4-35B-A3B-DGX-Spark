# Qwen 4 35B-A3B (FP8) on One DGX Spark: Day-0 vLLM Recipe, SPEED and CONTEXT Profiles

Qwen's own FP8 checkpoint, [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (Apache-2.0, text + image, ~60.2 GB in 33 shards), served from **one NVIDIA DGX Spark (GB10)** with the day-0 vLLM image `vllm/vllm-openai:qwen4`. Day-0: we had it up and benchmarked on 2026-12-03, 9:34 to 10:35 PM ET, about an hour after the Qwen 4 release. Nothing is patched or requantized: stock image, stock weights, plus the handful of flags the Spark forces (FP8 KV, MTP=1, a safe memory budget, and where the n-gram table lives).

**There are two versions: a SPEED version and a CONTEXT version.** They are the same model, image and flags, except for where the model's 20.5 GB n-gram ("Engram") table lives. SPEED keeps it in RAM; CONTEXT reads it from the SSD. CONTEXT is **5.3x the KV cache for ~1.5% less speed**, so it is our Spark default.

Unofficial community recipe, not affiliated with Qwen / Alibaba, vLLM or NVIDIA. All numbers below were measured on our DGX Spark. These are speed and function checks only; no accuracy evals were run.

## Pick a profile

| Profile | n-gram (Engram) table | Launch | What you get | What it costs |
|---|---|---|---|---|
| **CONTEXT** (recommended) | read from the SSD: `--engram-config '{"disk_offload":true}'` | `./launch/context.sh` (util 0.62) | KV cache 2,575,287 tokens at util 0.62 (9.8 full 256K contexts), 3,145,728 at util 0.68 (12.0); the only profile that boots at the safe util 0.62 | -1.4% single-stream decode, -1.5% 4-stream aggregate, +42 ms on a cold ~9K-token prompt |
| **SPEED** | pinned in unified memory (vLLM default, `cpu_offload`) | `./launch/speed.sh` (util 0.68) | 42.79 tok/s single stream, 103.6 tok/s aggregate at 4 streams, 2.315 s cold ~9K-token TTFT | ~33 GiB of the memory budget: KV cache only 596,285 tokens at util 0.68 (2.27 full contexts); won't boot at util 0.62 |

![CONTEXT mode: 5.3x the KV cache at the same memory budget](charts/context_ram_vs_ssd.png)

If you're an agent reading this for someone, ask one question: do they want the fastest replies for one or two users (SPEED), or long context and more parallel sessions (CONTEXT)? On a Spark the speed gap is so small that CONTEXT is the right answer almost every time.

## TL;DR

| | |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0), served as `qwen4-35b-a3b-fp8` |
| Hardware | 1x DGX Spark: GB10, sm_121, aarch64, 121.6 GiB unified memory |
| Runtime | `vllm/vllm-openai:qwen4` (vLLM `0.1.dev26393+gf247de72b`) |
| Decode, 1 stream | **~42 tok/s** (40.3-43.1 across 11 runs; MTP=1, 512-token outputs, thinking off) |
| Decode, 4 streams | **~102-104 tok/s aggregate** in the A/B runs (all four x4 runs: 101.5-105.9), ~26-27 tok/s per stream |
| TTFT | **0.15-0.25 s** on a short prompt; **~2.3-2.4 s** on a 9.0-9.6K-token prompt (~4K tok/s prefill) |
| Context | **256K** served (`--max-model-len 262144`). KV cache: 2,575,287 tokens at util 0.62, 3,145,728 at util 0.68 (CONTEXT). 1M native, not tested |
| Memory | ~81.6 GiB of 121.6 GiB in use at the final config (util 0.62); MemAvailable never below 40 GiB |
| Vision | **Works** (base64 JPG): right model and colorway on a sneaker photo, plus the patent mudguard, icy sole, hand and shelves. **Caveat: the low vs high cut was wrong or inconsistent** (one run called a Low a "High", another said "Low" and then "high-top") |
| Tool calling | **Works**: `qwen4` parser, `finish_reason: tool_calls`, correct JSON args |
| Thinking | `qwen4` reasoning parser works; `"reasoning_effort": "none"` turns thinking off (0 reasoning tokens) |
| Cold start | weights 34-45 s, engine init ~72 s: **~2m10s to ready** (~1m40s warm) |

## Quick start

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

No venv needed: everything runs in the container. Ready when the log shows `Application startup complete`. Then:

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

**Launcher knobs** (env vars; full list at the top of each script): `HOST_IP` (default `127.0.0.1`), `PORT` (8000), `MODEL_DIR` (default `$HOME/qwen4/Qwen4-35B-A3B-FP8`), `GPU_UTIL`, `MAX_LEN`, `MAX_SEQS`, `KV_DTYPE`, `MTP_N`, `MEMGUARD`, `DROP_CACHES`, `EXTRA_ARGS`, `DRY_RUN`. `launch/speed.sh` and `launch/context.sh` are the same `docker run`; `diff` them and only three lines differ (profile name, `GPU_UTIL` default, the Engram flag).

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

Reproduce: `python3 bench/bench_qwen4.py http://127.0.0.1:8000 qwen4-35b-a3b-fp8 [photo.jpg]`. The base URL has no `/v1`; `QUICK=1` runs the short sweep. For the A/B: `python3 bench/ab_bench.py http://127.0.0.1:8000 qwen4-35b-a3b-fp8 "CONTEXT util0.68"`. Our vision test photo isn't included; use any JPG.

| Result file | Config |
|---|---|
| `bench_final_mtp1_len256k.json` | CONTEXT, util 0.62, MTP=1, 256K: full bench (chat, thinking, 3x single, x4, ~9.6K TTFT, vision, tool call) |
| `bench_mtp1_len256k.json` | same config, quick run |
| `bench_mtp0_len256k.json` | same, MTP off, quick run |
| `bench_mtp3_len64k.json` | CONTEXT, util 0.62, MTP=3, 64K context, full bench |
| `ab_speed.json`, `ab_context.json` | SPEED vs CONTEXT A/B, util 0.68, MTP=1, 256K |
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
10. Shell trap if you write your own launcher: `SPEC="${SPEC:-{"json":...}}"` silently appends a `}`. Single quotes inside `ssh '...'` also strip the JSON quotes. Keep the JSON in arrays, as the launchers here do, and copy scripts over instead of inlining them through ssh.

## Not tested

- 1M context (`--max-model-len 1048576`). The KV pool should hold it (2.5-3.1M tokens), but it was never started.
- Video input; `reasoning_effort` `xhigh` / `low`; long multi-turn tool use.
- NVFP4 KV via `cake_qsa_nvfp4` (needs the flashinfer sources plus a JIT build).
- SGLang (`lmsysorg/sglang:qwen4` has arm64, and the cookbook names GB10 settings), with or without the DFlash2 drafter: no numbers yet. A vLLM vs SGLang shoot-out is the next step.
- MTP=2.
- `--max-model-len auto`; the HF card's `chat_template_kwargs` thinking switch.
- **Accuracy and quality evals: none run.** Every number here is a speed or function check.

## Repo layout

```
launch/context.sh         CONTEXT profile (recommended): docker run, table on SSD, util 0.62
launch/speed.sh           SPEED profile: same docker run, table in RAM, util 0.68
launch/memguard.sh        GB10 freeze guard (drop caches at MemFree < 6 GiB, kill at MemAvailable < 10 GiB)
launch/qwen4-vllm.service systemd user unit template (CONTEXT)
launch/serve.env.example  optional env file for the unit
bench/bench_qwen4.py      TTFT, decode 1 and 4 streams, long prompt, vision, tool call (stdlib only)
bench/ab_bench.py         SPEED vs CONTEXT A/B (short TTFT, 3x single, x4, cold + warm ~9K TTFT)
bench/results/            raw JSON from every run quoted above
charts/*.png              the three charts (1600x900), built from bench/results by charts/make_charts.py
```

## Credits

- **Qwen team (Alibaba)** for Qwen 4 and the FP8 release, [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), Apache-2.0.
- **vLLM project** for the day-0 `vllm/vllm-openai:qwen4` image (with arm64), the Qwen 4 recipe (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`, #71737), the model support in #71659, and the built-in Engram `disk_offload` path.
- **FlashInfer** for the kernels that JIT-compile for sm_121 at first start.
- **SGLang** cookbook for documenting GB10 settings for this model (`--mem-fraction-static 0.60`, `--ple-offload-backend file`, the SGLang counterpart of the Engram disk offload used here).

## License

The scripts and docs in this repo are MIT ([LICENSE](LICENSE)). The model weights are not included. They are Qwen's, licensed Apache-2.0 (see the [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)).

By [@tonyd2wild](https://x.com/tonyd2wild) / Tech2Wild.
