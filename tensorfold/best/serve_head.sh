#!/usr/bin/env bash
# Near-lossless MXFP8 lm_head-only config (12-05): attention + shared experts + hyper-connections stay stock BF16;
# only lm_head [248320, 2048] is MXFP8/32 (0.95 GiB -> 0.49 GiB, 4 s) on TensorFold + patches/mxfp8-head-hc.diff.
# Preserves one-shot arithmetic accuracy (240/400 vs 237/400 stock) and 0.9923 top-1 agreement while adding +7% speed.
#   best/serve_head.sh [start|stop]      CONTEXT=N (default 262144)   PCACHE=N GiB prompt cache (default 0)
# Build once:  ~/qwen4/venv/bin/python mx8_convert.py ~/qwen4/tensorfold/serve ~/tf-speedrun/models/serve-head-mx8 --head-only
set -euo pipefail
cd ~/tf-speedrun
if [ "${1:-start}" = stop ]; then exec ./tf.sh stop; fi
if systemctl --user is-active -q qwen4-vllm; then echo "qwen4-vllm is running; stop it first"; exit 1; fi
export MODEL_DIR=${MODEL_DIR:-$HOME/tf-speedrun/models/serve-head-mx8}
[ -f "$MODEL_DIR/mx8-dense.safetensors" ] || { echo "no head checkpoint at $MODEL_DIR; run mx8_convert.py --head-only first"; exit 1; }
export BIN=${BIN:-$HOME/tf-speedrun/tfbin-mx8head/bin/tensorfold-native}
export TF_FLASHNEXT_TABLE_WARM=1 TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384
CONTEXT=${CONTEXT:-262144} PCACHE=${PCACHE:-0} exec ./tf.sh start head_mx8 dflash2
