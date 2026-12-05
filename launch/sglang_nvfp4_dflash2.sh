#!/usr/bin/env bash
# Qwen 4 35B-A3B NVFP4 + DFlash2 drafter on one DGX Spark (GB10, 128 GB unified memory), served by SGLang.
#
# TIER: NVFP4 + DFlash2 (SGLang). Fastest single stream on release night; launch/tensorfold.sh has since passed it:
#   49.1 tok/s single stream, 115.6 tok/s aggregate at 4 streams, 2.15 s cold ~9K-token TTFT (see README).
#   Target:  RadixArk/Qwen4-35B-A3B-NVFP4 (Apache-2.0; experts NVFP4 W4A4, n-gram table FP8, 46.9 GB)
#   Drafter: RadixArk/Qwen4-35B-A3B-Dflash2 (0.75 GB; no license on its card, so download it yourself)
#   SGLang:  PR #55182 branch ("Qwen4 day-0 support") installed in a venv; see README "NVFP4 + DFlash2 (SGLang)".
#   First boot takes ~9-13 min (TileLang / FlashInfer / ptxas JIT + CUDA-graph capture).
#   Flags are exactly what we ran on GB10 (mem 0.65; --no-ple-offload-embedding for NVFP4).
#
# Knobs (environment):
#   HOST_IP      address SGLang binds (default 127.0.0.1 = this machine only)
#   PORT         port (default 8000)
#   MODEL_DIR    target checkpoint (default $HOME/qwen4/Qwen4-35B-A3B-NVFP4)
#   DRAFT_DIR    drafter checkpoint (default $HOME/qwen4/Qwen4-35B-A3B-Dflash2)
#   DFLASH       1 = use the DFlash2 drafter (default), 0 = no speculative decoding
#   SERVED       served model name (default qwen4-35b-a3b-nvfp4)
#   SGLANG_VENV  venv with SGLang installed (default $HOME/qwen4/venv)
#   MEM          --mem-fraction-static (default 0.65; cookbook GB10 value with DFlash2)
#   CTX          --context-length (default 262144)
#   PLE_ARGS     PLE (n-gram table) placement flags. Default --no-ple-offload-embedding (our NVFP4 run).
#                For the Qwen FP8 target use PLE_ARGS= (empty), as in our FP8 + DFlash2 run.
#   QWEN4_HOME   where memguard writes its logs (default $HOME/qwen4)
#   MEMGUARD     1 = run launch/memguard.sh next to the server (default 1)
#   DROP_CACHES  1 = drop the page cache before boot (default 1; needs passwordless sudo for tee, else skipped)
#   EXTRA_ARGS   extra SGLang arguments, appended as-is (word-split)
#   DRY_RUN      1 = print the command and exit
set -euo pipefail

HOST_IP="${HOST_IP:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-$HOME/qwen4/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/qwen4/Qwen4-35B-A3B-Dflash2}"
DFLASH="${DFLASH:-1}"
SERVED="${SERVED:-qwen4-35b-a3b-nvfp4}"
SGLANG_VENV="${SGLANG_VENV:-$HOME/qwen4/venv}"
MEM="${MEM:-0.65}"
CTX="${CTX:-262144}"
PLE_ARGS="${PLE_ARGS---no-ple-offload-embedding}"
QWEN4_HOME="${QWEN4_HOME:-$HOME/qwen4}"
MEMGUARD="${MEMGUARD:-1}"
DROP_CACHES="${DROP_CACHES:-1}"
DRY_RUN="${DRY_RUN:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD=("$SGLANG_VENV/bin/python" -m sglang.launch_server
  --model-path "$MODEL_DIR"
  --served-model-name "$SERVED"
  --host "$HOST_IP" --port "$PORT"
  --trust-remote-code
  --reasoning-parser qwen4 --tool-call-parser qwen4
  --context-length "$CTX"
  --mem-fraction-static "$MEM"
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16
  --chunked-prefill-size 8192
  --max-running-requests 8)
if [ "$DFLASH" = "1" ]; then
  CMD+=(--speculative-algorithm DFLASH
    --speculative-draft-model-path "$DRAFT_DIR"
    --speculative-dflash-block-size 8
    --speculative-draft-kv-cache-dtype bf16
    --speculative-use-block-verification)
fi
read -r -a PLE <<< "$PLE_ARGS"
CMD+=(${PLE[@]+"${PLE[@]}"})
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

if [ "$DRY_RUN" = "1" ]; then
  echo "# tier: sglang + $( [ "$DFLASH" = "1" ] && echo dflash2 || echo no-drafter )"
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

if [ ! -x "$SGLANG_VENV/bin/python" ]; then
  echo "No SGLang venv at $SGLANG_VENV (set SGLANG_VENV). Install steps: README, 'NVFP4 + DFlash2 (SGLang)'." >&2
  exit 1
fi
if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "No checkpoint at $MODEL_DIR (set MODEL_DIR). Download: hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir $MODEL_DIR" >&2
  exit 1
fi
if [ "$DFLASH" = "1" ] && [ ! -f "$DRAFT_DIR/config.json" ]; then
  echo "No drafter at $DRAFT_DIR (set DRAFT_DIR, or DFLASH=0). Download: hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $DRAFT_DIR" >&2
  exit 1
fi
free_kb=$(df -Pk "$MODEL_DIR" | awk 'NR==2{print $4}')
if [ "${free_kb:-0}" -lt 10485760 ]; then
  echo "warning: less than 10 GB free on the checkpoint's disk" >&2
fi

if [ "$DROP_CACHES" = "1" ]; then
  sync
  echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 \
    || echo "note: page cache not dropped (needs passwordless sudo for: tee /proc/sys/vm/drop_caches)" >&2
fi

export HF_HUB_OFFLINE=1
SGL_PID=""; MG_PID=""
cleanup() {
  if [ -n "$MG_PID" ]; then kill "$MG_PID" 2>/dev/null || true; fi
  if [ -n "$SGL_PID" ] && kill -0 "$SGL_PID" 2>/dev/null; then
    kill -TERM "$SGL_PID" 2>/dev/null || true
    wait "$SGL_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[sglang] serving on http://${HOST_IP}:${PORT}/v1 (model ${SERVED}), mem ${MEM}, first boot ~9-13 min" >&2
"${CMD[@]}" &
SGL_PID=$!
if [ "$MEMGUARD" = "1" ]; then
  # SGLang runs on the host (no container): the guard kills the server and its worker processes.
  QWEN4_HOME="$QWEN4_HOME" KILL_CMD="pkill -KILL -P $SGL_PID; kill -KILL $SGL_PID" "$SCRIPT_DIR/memguard.sh" &
  MG_PID=$!
fi
wait "$SGL_PID"
