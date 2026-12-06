#!/usr/bin/env bash
# Qwen 4 35B-A3B NVFP4 + DFlash2 drafter on one DGX Spark (GB10, 128 GB unified memory), served by TensorFold.
#
# TIER: TensorFold NVFP4 + DFlash2, the FASTEST tier in this repo and the default pick (see README).
#   PROFILE=lossless (default): RadixArk's NVFP4 weights untouched. Greedy output is byte-identical to TensorFold's
#                               plain decode (48/48). Numbers are in the README tier table.
#   PROFILE=head:               MXFP8 lm_head only (+0.5 GB shard); +7% single-stream with stock one-shot arithmetic
#                               accuracy (240/400) and 0.9923 top-1 agreement. Requires patches/mxfp8-head-hc.diff.
#   PROFILE=fast:               same engine and knobs on the 320-tensor MXFP8 dense hybrid checkpoint made by
#                               tensorfold/mx8_convert.py. About 18% more total tok/s. The weights change, and one-shot
#                               arithmetic with thinking off gets worse (README, "TensorFold").
#   PROFILE=fast-plus:          all dense projections + lm_head + hyper-connections in MXFP8 (+2.2 GB shard; 563 tensors).
#                               Fastest config: 125.5 tok/s suite mean / 100.0 weighted (+14.5% over fast, +34.4% over
#                               lossless), 75.1 tok/s 1u, 223.3 tok/s 8u. Requires patches/mxfp8-head-hc.diff.
#   Engine:  TensorFold (github.com/ashhart/TensorFold) at c05d9ff3 + the four patches of keys' recipe
#            (github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), built from source with scripts/build.sh
#            (plus tensorfold/patches/mxfp8-head-hc.diff for PROFILE=head or PROFILE=fast-plus).
#   Target:  RadixArk/Qwen4-35B-A3B-NVFP4 (Apache-2.0).   Drafter: RadixArk/Qwen4-35B-A3B-Dflash2 (no license on its card).
#   Ready in about 30 seconds: poll /v1/models.
#
# Knobs (environment):
#   PROFILE      lossless (default), head, fast, or fast-plus
#   HOST_IP      address the server binds (default 127.0.0.1 = this machine only)
#   PORT         port (default 8000)
#   TF_BIN       tensorfold-native binary (default $HOME/qwen4/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/bin/tensorfold-native)
#   MODEL_DIR    RadixArk NVFP4 checkpoint (default $HOME/qwen4/Qwen4-35B-A3B-NVFP4)
#   DRAFT_DIR    drafter checkpoint (default $HOME/qwen4/Qwen4-35B-A3B-Dflash2)
#   DFLASH       1 = DFlash2 drafter (default), 0 = plain decode (--no-drafts)
#   SERVED       served model name (default qwen4-35b-a3b-nvfp4)
#   QWEN4_HOME   where the serve folders and memguard logs go (default $HOME/qwen4)
#   SERVE_DIR    folder the engine reads for PROFILE=lossless (default $QWEN4_HOME/tensorfold/serve). The launcher makes
#                it: symlinks to the checkpoint's shards and configs plus the files in its tokenizer-compat/ folder.
#   HEAD_DIR     lm_head-only MXFP8 folder for PROFILE=head (default $QWEN4_HOME/tensorfold/serve-head-mx8).
#   FAST_DIR     hybrid checkpoint folder for PROFILE=fast (default $QWEN4_HOME/tensorfold/serve-mx8). Made once by
#                tensorfold/mx8_convert.py; the launcher prints the command if it is missing.
#   FAST_PLUS_DIR  full MXFP8 folder for PROFILE=fast-plus (default $QWEN4_HOME/tensorfold/serve-fast-plus).
#   CTX          --context per stream (default 262144; the engine sizes 8 streams at 262K, 5 at 524K)
#   PCACHE       --prompt-cache-gib (default 0 = off; 8 makes follow-up turns on a long prefix start in ~0.1 s,
#                but replies after a cache hit decode about 12% slower with the drafter)
#   GUARD_GIB    memguard kills the server when MemAvailable falls under this (default 14; every run here used 14)
#   MIN_AVAIL_GIB  refuse to load with less MemAvailable than this (default 60: another server is probably running)
#   MEMGUARD     1 = run launch/memguard.sh next to the server (default 1)
#   DROP_CACHES  1 = drop the page cache before boot (default 1; needs passwordless sudo for tee, else skipped)
#   EXTRA_ARGS   extra `tensorfold serve` arguments, appended as-is (word-split)
#   DRY_RUN      1 = print the environment and command, then exit
#   TF_FLASHNEXT_TABLE_WARM, TF_DFLASH_GRAPH, TF_Q35_DFLASH_ABSORB_BATCH, TF_FLASHNEXT_CHUNK_SOLO
#                the four engine knobs this tier sets (below). Set one to 0 (CHUNK_SOLO: 8192) to switch it back.
set -euo pipefail

PROFILE="${PROFILE:-lossless}"
HOST_IP="${HOST_IP:-127.0.0.1}"
PORT="${PORT:-8000}"
TF_BIN="${TF_BIN:-$HOME/qwen4/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/bin/tensorfold-native}"
MODEL_DIR="${MODEL_DIR:-$HOME/qwen4/Qwen4-35B-A3B-NVFP4}"
DRAFT_DIR="${DRAFT_DIR:-$HOME/qwen4/Qwen4-35B-A3B-Dflash2}"
DFLASH="${DFLASH:-1}"
SERVED="${SERVED:-qwen4-35b-a3b-nvfp4}"
QWEN4_HOME="${QWEN4_HOME:-$HOME/qwen4}"
SERVE_DIR="${SERVE_DIR:-$QWEN4_HOME/tensorfold/serve}"
HEAD_DIR="${HEAD_DIR:-$QWEN4_HOME/tensorfold/serve-head-mx8}"
FAST_DIR="${FAST_DIR:-$QWEN4_HOME/tensorfold/serve-mx8}"
FAST_PLUS_DIR="${FAST_PLUS_DIR:-$QWEN4_HOME/tensorfold/serve-fast-plus}"
CTX="${CTX:-262144}"
PCACHE="${PCACHE:-0}"
GUARD_GIB="${GUARD_GIB:-14}"
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-60}"
MEMGUARD="${MEMGUARD:-1}"
DROP_CACHES="${DROP_CACHES:-1}"
DRY_RUN="${DRY_RUN:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The four knobs behind this tier's numbers. All four leave greedy output byte-identical to plain decode.
export TF_FLASHNEXT_TABLE_WARM="${TF_FLASHNEXT_TABLE_WARM:-1}"        # read the 19 GiB n-gram table into the page cache after load: +6% decode
export TF_DFLASH_GRAPH="${TF_DFLASH_GRAPH:-1}"                        # CUDA-graph replay of the drafter's holds and absorbs: +1.5% decode
export TF_Q35_DFLASH_ABSORB_BATCH="${TF_Q35_DFLASH_ABSORB_BATCH:-1}"  # shared-round absorbs as one pass: +3% at 4 streams, +6% at 8
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-16384}"    # 16K-row prompt passes when alone: -3% TTFT at 9K-32K tokens

case "$PROFILE" in
  lossless)  RUN_DIR="$SERVE_DIR" ;;
  head)      RUN_DIR="$HEAD_DIR" ;;
  fast)      RUN_DIR="$FAST_DIR" ;;
  fast-plus) RUN_DIR="$FAST_PLUS_DIR" ;;
  *) echo "PROFILE must be lossless, head, fast, or fast-plus (got: $PROFILE)" >&2; exit 1 ;;
esac

CMD=("$TF_BIN" serve "$RUN_DIR"
  --host "$HOST_IP" --port "$PORT"
  --name "$SERVED"
  --context "$CTX"
  --prompt-cache-gib "$PCACHE")
if [ "$DFLASH" = "1" ]; then
  CMD+=(--drafter "$DRAFT_DIR")
else
  CMD+=(--no-drafts)
fi
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

if [ "$DRY_RUN" = "1" ]; then
  echo "# tier: tensorfold $PROFILE + $( [ "$DFLASH" = "1" ] && echo dflash2 || echo no-drafter )"
  env | grep -E '^TF_(FLASHNEXT|DFLASH|Q35)_' | sort
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

if [ ! -x "$TF_BIN" ]; then
  echo "No TensorFold binary at $TF_BIN (set TF_BIN). Build steps: README, 'TensorFold NVFP4 + DFlash2'." >&2
  exit 1
fi
if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "No checkpoint at $MODEL_DIR (set MODEL_DIR). Download: hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir $MODEL_DIR" >&2
  exit 1
fi
if [ ! -f "$MODEL_DIR/tokenizer-compat/tokenizer.json" ]; then
  echo "No tokenizer-compat/ folder in $MODEL_DIR: TensorFold needs the checkpoint's standard tokenizer.json and chat template." >&2
  exit 1
fi
if [ "$DFLASH" = "1" ] && [ ! -f "$DRAFT_DIR/config.json" ]; then
  echo "No drafter at $DRAFT_DIR (set DRAFT_DIR, or DFLASH=0). Download: hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $DRAFT_DIR" >&2
  exit 1
fi

# The folder the engine reads: the checkpoint's shards and configs, plus a standard tokenizer.json and chat template.
mkdir -p "$SERVE_DIR"
for f in "$MODEL_DIR"/*.safetensors "$MODEL_DIR"/*.json; do ln -sfn "$f" "$SERVE_DIR/$(basename "$f")"; done
for f in "$MODEL_DIR"/tokenizer-compat/*; do ln -sfn "$f" "$SERVE_DIR/$(basename "$f")"; done

if [ "$PROFILE" = "fast" ] && [ ! -f "$FAST_DIR/mx8-dense.safetensors" ]; then
  REPO_DIR="$(dirname "$SCRIPT_DIR")"
  {
    echo "No hybrid checkpoint at $FAST_DIR. Make it once (about a minute, 1.4 GB, needs torch + safetensors):"
    echo "  python3 $REPO_DIR/tensorfold/mx8_convert.py $SERVE_DIR $FAST_DIR --shared"
    echo "  python3 $REPO_DIR/tensorfold/mx8_verify.py $SERVE_DIR $FAST_DIR"
  } >&2
  exit 1
fi
if [ "$PROFILE" = "head" ] && [ ! -f "$HEAD_DIR/mx8-dense.safetensors" ]; then
  REPO_DIR="$(dirname "$SCRIPT_DIR")"
  {
    echo "No lm_head MXFP8 checkpoint at $HEAD_DIR. Requires engine patch patches/mxfp8-head-hc.diff. Make once (~4s, 0.5 GB):"
    echo "  python3 $REPO_DIR/tensorfold/mx8_convert.py $SERVE_DIR $HEAD_DIR --head-only"
    echo "  python3 $REPO_DIR/tensorfold/mx8_verify.py $SERVE_DIR $HEAD_DIR"
  } >&2
  exit 1
fi
if [ "$PROFILE" = "fast-plus" ] && [ ! -f "$FAST_PLUS_DIR/mx8-dense.safetensors" ]; then
  REPO_DIR="$(dirname "$SCRIPT_DIR")"
  {
    echo "No fast-plus MXFP8 checkpoint at $FAST_PLUS_DIR. Requires engine patch patches/mxfp8-head-hc.diff. Make once (~30s, 2.2 GB):"
    echo "  python3 $REPO_DIR/tensorfold/mx8_convert.py $SERVE_DIR $FAST_PLUS_DIR --fast-plus"
    echo "  python3 $REPO_DIR/tensorfold/mx8_verify.py $SERVE_DIR $FAST_PLUS_DIR"
  } >&2
  exit 1
fi

free_kb=$(df -Pk "$MODEL_DIR" | awk 'NR==2{print $4}')
if [ "${free_kb:-0}" -lt 10485760 ]; then
  echo "warning: less than 10 GB free on the checkpoint's disk" >&2
fi
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  echo "Port $PORT is in use. One engine at a time on a Spark: stop the other server first (or set PORT)." >&2
  exit 1
fi

if [ "$DROP_CACHES" = "1" ]; then
  sync
  echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 \
    || echo "note: page cache not dropped (needs passwordless sudo for: tee /proc/sys/vm/drop_caches)" >&2
fi
avail_gib=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if [ "$avail_gib" -lt "$MIN_AVAIL_GIB" ]; then
  echo "Only $avail_gib GiB of memory available (need $MIN_AVAIL_GIB). Not loading: is another model server running?" >&2
  exit 1
fi

TF_PID=""; MG_PID=""
cleanup() {
  if [ -n "$MG_PID" ]; then kill "$MG_PID" 2>/dev/null || true; fi
  if [ -n "$TF_PID" ] && kill -0 "$TF_PID" 2>/dev/null; then
    kill -TERM "$TF_PID" 2>/dev/null || true
    wait "$TF_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[tensorfold] $PROFILE profile on http://${HOST_IP}:${PORT}/v1 (model ${SERVED}), context ${CTX}, ready in about 30 seconds" >&2
"${CMD[@]}" &
TF_PID=$!
if [ "$MEMGUARD" = "1" ]; then
  # TensorFold runs on the host (no container): the guard kills the server process.
  QWEN4_HOME="$QWEN4_HOME" KILL_BELOW_KB=$((GUARD_GIB * 1048576)) KILL_CMD="kill -KILL $TF_PID" "$SCRIPT_DIR/memguard.sh" &
  MG_PID=$!
fi
wait "$TF_PID"
