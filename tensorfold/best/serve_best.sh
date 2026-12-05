#!/usr/bin/env bash
# Best LOSSLESS TensorFold config from the 12-04 speed run: Qwen 4 35B-A3B (RadixArk NVFP4, weights untouched) + DFlash2 drafter.
# Greedy output is byte-identical to TensorFold plain decode (48/48 over 3 runs). 96.7-97.2 tok/s suite mean, 188 tok/s at 8 users.
# Starts under the 14 GiB MemAvailable guard (guard.sh). Serves http://127.0.0.1:8055/v1, model id "serve".
#   best/serve_best.sh [start|stop]      CONTEXT=N (default 262144)   PCACHE=N GiB prompt cache (default 0; 8 = fast follow-up turns)
# Stop qwen4-vllm first (systemctl --user stop qwen4-vllm): one engine at a time on this box.
# For the faster, not bit-identical profile see best/serve_fast.sh.
set -euo pipefail
cd ~/tf-speedrun
if [ "${1:-start}" = stop ]; then exec ./tf.sh stop; fi
if systemctl --user is-active -q qwen4-vllm; then echo "qwen4-vllm is running; stop it first"; exit 1; fi
export BIN=${BIN:-$HOME/tf-speedrun/tfbin/bin/tensorfold-native}   # the known-good engine build + libtfgrammar (json_schema, tool_choice required)
export TF_FLASHNEXT_TABLE_WARM=1         # read the 19 GiB n-gram table into the page cache after load: +6% decode at 1, 4 and 8 users
export TF_DFLASH_GRAPH=1                 # CUDA-graph replay of DFlash2 holds/absorbs: +1.5% decode
export TF_Q35_DFLASH_ABSORB_BATCH=1      # shared-round absorbs as one pass: +3% at 4 users, +6% at 8
export TF_FLASHNEXT_CHUNK_SOLO=16384     # 16K-row prompt passes when alone: -3% TTFT at 9K-32K, +5 GiB scratch
CONTEXT=${CONTEXT:-262144} PCACHE=${PCACHE:-0} exec ./tf.sh start best dflash2
