#!/usr/bin/env bash
# Memory guard for the model server on a DGX Spark. GB10 unified memory freezes the whole box instead of OOM-killing.
# Started by every launcher here (MEMGUARD=1), stopped when the server stops.
#   1) MemFree < 6 GiB       -> drop the page cache (reclaimable, but GB10 reclaims it too slowly under GPU allocations)
#   2) MemAvailable < 10 GiB -> docker kill the server container
# Logs events only, plus the lowest MemFree/MemAvailable seen (memguard_low.txt).
# Env: QWEN4_HOME (log dir, default $HOME/qwen4), CONTAINER (default qwen4-vllm),
#      KILL_CMD (optional shell command run instead of `docker kill $CONTAINER`, e.g. for the host-run SGLang tier),
#      KILL_BELOW_KB (MemAvailable kill line in kB, default 10485760 = 10 GiB; launch/tensorfold.sh sets 14 GiB).
# Dropping caches needs passwordless sudo for: tee /proc/sys/vm/drop_caches
QWEN4_HOME="${QWEN4_HOME:-$HOME/qwen4}"
CONTAINER="${CONTAINER:-qwen4-vllm}"
KILL_CMD="${KILL_CMD:-}"
KILL_BELOW_KB="${KILL_BELOW_KB:-10485760}"
mkdir -p "$QWEN4_HOME"
LOG="$QWEN4_HOME/memguard.log"
LOW="$QWEN4_HOME/memguard_low.txt"
minfree=999999999; minavail=999999999
while true; do
  read -r free avail < <(awk '/^MemFree/{f=$2} /^MemAvailable/{a=$2} END{print f, a}' /proc/meminfo)
  if [ "$free" -lt "$minfree" ] || [ "$avail" -lt "$minavail" ]; then
    [ "$free" -lt "$minfree" ] && minfree=$free
    [ "$avail" -lt "$minavail" ] && minavail=$avail
    echo "$(date -u +%FT%T) minMemFree=$((minfree/1048576))GiB minMemAvailable=$((minavail/1048576))GiB" > "$LOW"
  fi
  if [ "$free" -lt 6291456 ]; then
    echo "$(date -u +%FT%T) MemFree ${free}kB low -> drop_caches" >> "$LOG"
    { sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; } >> "$LOG" 2>&1
  fi
  if [ "$avail" -lt "$KILL_BELOW_KB" ]; then
    if [ -n "$KILL_CMD" ]; then
      echo "$(date -u +%FT%T) MemAvailable ${avail}kB -> $KILL_CMD" >> "$LOG"
      bash -c "$KILL_CMD" >/dev/null 2>&1
    else
      echo "$(date -u +%FT%T) MemAvailable ${avail}kB -> docker kill $CONTAINER" >> "$LOG"
      docker kill "$CONTAINER" >/dev/null 2>&1
    fi
    sleep 20
  fi
  sleep 1
done
