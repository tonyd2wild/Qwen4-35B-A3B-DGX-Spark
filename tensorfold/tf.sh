#!/usr/bin/env bash
# TensorFold launcher for the speed run (always under the 14 GiB memory guard).
#   tf.sh start LABEL [dflash2|mtp|plain] [extra serve flags...]   env: CONTEXT (65536), BIN, any TF_* knobs
#   tf.sh stop
set -uo pipefail
R=~/tf-speedrun; mkdir -p $R/logs
BIN="${BIN:-$HOME/tf-keys/repo/bin/tensorfold-native}"
M=~/tf-keys/models; PORT=8055; SERVE="${MODEL_DIR:-$M/serve}"
stop() {
  pkill -f "bin/tensorfold-native serve" 2>/dev/null
  for _ in $(seq 1 60); do pgrep -f "bin/tensorfold-native serve" >/dev/null || break; sleep 0.5; done
  pkill -9 -f "bin/tensorfold-native serve" 2>/dev/null; pkill -f "tf-speedrun/guard.sh" 2>/dev/null; true
}
if [ "${1:-}" = stop ]; then stop; echo stopped; exit 0; fi
[ "${1:-}" = start ] || { sed -n 2,4p "$0"; exit 1; }
LABEL=$2; MODE=${3:-dflash2}; shift 3 || shift $#
stop
sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 60 ] || { echo "only ${avail}G available, not loading"; exit 1; }
ARGS=(serve "$SERVE" --port $PORT --context "${CONTEXT:-65536}" --prompt-cache-gib "${PCACHE:-0}")
case $MODE in dflash2) ARGS+=(--drafter "$M/Qwen4-35B-A3B-Dflash2");; plain) ARGS+=(--no-drafts);; mtp) ;; esac
LOG=$R/logs/serve_$LABEL.log
{ echo "# $(date -u) $LABEL mode=$MODE CONTEXT=${CONTEXT:-65536} $*"; env | grep -E '^TF_' ; } > $LOG
t0=$(date +%s.%N)
setsid "$BIN" "${ARGS[@]}" "$@" >> "$LOG" 2>&1 < /dev/null &
pid=$!
setsid nohup $R/guard.sh "$LABEL" > /dev/null 2>&1 < /dev/null &
for _ in $(seq 1 400); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    t1=$(date +%s.%N); echo "READY $LABEL load_s=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}")"; echo "# READY load_s=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}")" >> $LOG
    grep -iE "streams|GiB|reserve|block|tap|ring|warn|error" $LOG | grep -v "loaded layer" | head -12; exit 0
  fi
  kill -0 $pid 2>/dev/null || { echo "EXITED"; tail -20 $LOG; exit 1; }
  sleep 0.5
done
echo "TIMEOUT"; tail -5 $LOG; exit 1
