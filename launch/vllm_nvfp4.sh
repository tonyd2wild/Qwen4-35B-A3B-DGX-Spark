#!/usr/bin/env bash
# Qwen 4 35B-A3B NVFP4 on one DGX Spark with the day-0 vLLM image: the CONTEXT profile with RadixArk's NVFP4 checkpoint.
#
# TIER: vLLM NVFP4 + MTP=1 (CONTEXT, util 0.62). Best cold TTFT and largest KV pool we measured; takes images and penalties:
#   48.1 tok/s single stream, 140.9 tok/s aggregate at 4 streams, 1.79 s cold ~9K-token TTFT,
#   KV cache 3,577,711 tokens, ready in ~1m50s (see README).
#   Checkpoint: RadixArk/Qwen4-35B-A3B-NVFP4 (Apache-2.0; experts NVFP4 W4A4, n-gram table FP8, 46.9 GB).
#   vLLM loads it as ModelOpt MIXED_PRECISION; the experts run on FlashInfer NVFP4 (w=nvfp4, a=nvfp4) kernels.
#
# Same knobs as launch/context.sh; this only changes the defaults below.
MODEL_DIR="${MODEL_DIR:-$HOME/qwen4/Qwen4-35B-A3B-NVFP4}" \
SERVED="${SERVED:-qwen4-35b-a3b-nvfp4}" \
HF_REPO="${HF_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}" \
  exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/context.sh" "$@"
