#!/usr/bin/env bash
# FASTEST TensorFold config from the 12-04 speed run: the MXFP8 dense hybrid checkpoint + DFlash2 drafter.
# Same RadixArk NVFP4 experts and FP8 n-gram table; the 320 dense attention / shared-expert projections are converted
# from BF16 to MXFP8/32 (tools: mx8_convert.py, 55 s, one extra 1.4 GB shard). About +14% suite mean and +18% total throughput
# over serve_best.sh. NOT bit-identical to the BF16 weights (8-bit dense format); see RESULTS.md for the quality checks.
#   best/serve_fast.sh [start|stop]      CONTEXT=N (default 262144)   PCACHE=N GiB prompt cache (default 0)
# Build the hybrid once:  ~/qwen4/venv/bin/python mx8_convert.py ~/tf-keys/models/serve ~/tf-speedrun/models/serve-mx8 --shared
set -euo pipefail
cd ~/tf-speedrun
if [ "${1:-start}" = stop ]; then exec ./tf.sh stop; fi
if systemctl --user is-active -q qwen4-vllm; then echo "qwen4-vllm is running; stop it first"; exit 1; fi
export MODEL_DIR=${MODEL_DIR:-$HOME/tf-speedrun/models/serve-mx8}
[ -f "$MODEL_DIR/mx8-dense.safetensors" ] || { echo "no hybrid checkpoint at $MODEL_DIR; run mx8_convert.py first"; exit 1; }
export BIN=${BIN:-$HOME/tf-speedrun/tfbin/bin/tensorfold-native}
export TF_FLASHNEXT_TABLE_WARM=1 TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384
CONTEXT=${CONTEXT:-262144} PCACHE=${PCACHE:-0} exec ./tf.sh start fast dflash2
