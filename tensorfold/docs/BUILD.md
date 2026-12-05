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

## MXFP8 dense hybrid checkpoint

No engine change. One Python script, torch + safetensors:

```
python mx8_convert.py <RadixArk NVFP4 model dir> <new dir> --shared
```

It symlinks every file of the source folder, writes one new shard `mx8-dense.safetensors` (1.37 GiB) with the converted
tensors (`<name>.weight` as F8_E4M3, `<name>.weight_scale` as U8), an index that points those names at the new shard,
and a `config.json` whose `quantization_config.quantized_layers` lists each converted projection as
`{"quant_algo": "MXFP8", "group_size": 32}`. That is the dense format the engine's ModelOpt loader already accepts
(`cuda_config.zig: declared()`, `cuda_projection_load.zig: readMicro()`); RadixArk simply ships those tensors as BF16.
