#!/usr/bin/env bash
# FAST-PLUS TensorFold config from the 12-05 follow-up: attention + shared experts + lm_head + hyper-connections
# converted to MXFP8/32 (563 tensors, 4.23 GiB BF16 -> 2.18 GiB MXFP8, 30 s) on TensorFold + patches/mxfp8-head-hc.diff.
#   best/serve_fast_plus.sh [start|stop]      CONTEXT=N (default 262144)   PCACHE=N GiB prompt cache (default 0)
# Build once:  ~/qwen4/venv/bin/python mx8_convert.py ~/qwen4/tensorfold/serve ~/tf-speedrun/models/serve-fast-plus --fast-plus
set -euo pipefail
cd ~/tf-speedrun
if [ "${1:-start}" = stop ]; then exec ./tf.sh stop; fi
if systemctl --user is-active -q qwen4-vllm; then echo "qwen4-vllm is running; stop it first"; exit 1; fi
export MODEL_DIR=${MODEL_DIR:-$HOME/tf-speedrun/models/serve-fast-plus}
[ -f "$MODEL_DIR/mx8-dense.safetensors" ] || { echo "no fast-plus checkpoint at $MODEL_DIR; run mx8_convert.py --fast-plus first"; exit 1; }
export BIN=${BIN:-$HOME/tf-speedrun/tfbin-mx8head/bin/tensorfold-native}
export TF_FLASHNEXT_TABLE_WARM=1 TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384
CONTEXT=${CONTEXT:-262144} PCACHE=${PCACHE:-0} exec ./tf.sh start fast_plus dflash2
