# Build notes

Everything here was built from source on the DGX Spark (GB10, aarch64, CUDA sm_121). No prebuilt binaries were run.

## Engine

TensorFold at c05d9ff3 plus the four patches of the published Qwen 4 35B-A3B recipe (FP8 n-gram table, ModelOpt NVFP4
experts, DFlash2 drafter over the target's taps). That build is the "known-good" binary every number in RESULTS.md was
measured on (sha256 34fa9f3a...). Zig 0.17.0 (aarch64 linux), nvcc from /usr/local/cuda.

```
zig build native -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dflashnext-shape=a3b --prefix zig-out
```

A full build takes about 8.5 minutes on the Spark. `build_tf.sh NAME` in this repo wraps it: niced, with its own zig cache,
and with a watcher that kills the build if MemAvailable drops under 14 GiB (unified memory: a starved box freezes).

## Grammar library (response_format json_schema, tool_choice required)

The engine loads `lib/libtfgrammar.so` next to `bin/` when it exists; without it, schema-constrained requests are refused.

```
git clone --depth 1 --branch v0.2.8 https://github.com/mlc-ai/xgrammar build-grammar/xgrammar      # 9778737
cd build-grammar/TensorFold/zig
zig build grammar -Dxgrammar=../../xgrammar --prefix zig-out-grammar
mkdir -p ~/tf-speedrun/tfbin/{bin,lib}
cp <known-good>/bin/tensorfold-native ~/tf-speedrun/tfbin/bin/
cp zig-out-grammar/lib/libtfgrammar.so ~/tf-speedrun/tfbin/lib/
```

The engine binary in `tfbin/` is byte-identical to the known-good one; only the library is new.

## Depth-rule tuning build (optional)

`patches/depth-tune.diff` adds three env knobs to `zig/src/core/lanes/depth.zig` (13 lines). Apply on top of the recipe's
source tree, build with the command above, install into `tfbin-depth/`. Without a `TFX_` variable set the patched binary
behaves exactly like the stock one (measured: 74.23 vs 74.5 tok/s weighted, inside noise; outputs identical).

## MXFP8 `lm_head` and hyper-connection build (`patches/mxfp8-head-hc.diff`)

`patches/mxfp8-head-hc.diff` (188 lines across 6 Zig files) enables `PROFILE=head` (`lm_head` MXFP8 only) and
`PROFILE=fast-plus` (attention + shared experts + `lm_head` + hyper-connections MXFP8). TensorFold's `qmmf` CUDA
kernels already support `.mxfp8` for both `lm_head` and `hyper_connection` projections; the patch wires `.f8_e4m3`
through the target head loader (`cuda_prompt.zig`), host-side MXFP8-to-BF16 LUT unpacking for DFlash2/MTP draft head
packing (`cuda_projection_load.zig`, `cuda_dflash.zig`, `cuda_mtp.zig`, `cuda_mtp_load.zig`), and hyper-connection
loader (`cuda_prompt_wt.zig`). Without an `.f8_e4m3` head/HC checkpoint, the binary behaves identically to stock.

```bash
cd ~/tf-speedrun/build-grammar/TensorFold
git apply /path/to/Qwen4-35B-A3B-DGX-Spark/tensorfold/patches/mxfp8-head-hc.diff
~/tf-speedrun/build_tf.sh mx8head
# binary + grammar lib -> ~/tf-speedrun/tfbin-mx8head/{bin/tensorfold-native,lib/libtfgrammar.so}
```

## MXFP8 dense hybrid checkpoint

`mx8_convert.py` symlinks every unmodified file of the source folder, writes one new shard `mx8-dense.safetensors`
with `<name>.weight` as `F8_E4M3` and `<name>.weight_scale` as `U8`, updates `model.safetensors.index.json`, and
records `{"quant_algo": "MXFP8", "group_size": 32}` in `config.json`:

```bash
# Original FAST (320 attention + shared-expert tensors, 2.65 GiB -> 1.37 GiB, no engine patch needed):
python3 mx8_convert.py <RadixArk NVFP4 model dir> ~/qwen4/tensorfold/serve-mx8 --shared

# HEAD (lm_head only, 0.95 GiB -> 0.49 GiB, requires mxfp8-head-hc.diff):
python3 mx8_convert.py <RadixArk NVFP4 model dir> ~/qwen4/tensorfold/serve-head-mx8 --head-only

# FAST-PLUS (563 tensors: attention + shared experts + lm_head + hyper-connections, 4.23 GiB -> 2.18 GiB, requires mxfp8-head-hc.diff):
python3 mx8_convert.py <RadixArk NVFP4 model dir> ~/qwen4/tensorfold/serve-fast-plus --fast-plus
```
