#!/usr/bin/env bash
# Knob sweep on top of best + TF_FLASHNEXT_TABLE_WARM=1. Usage: sweep5.sh "LABEL:ENV=V[,ENV=V][;flags]" ...
# Each: 65K, 20 s for the table read-ahead, greedy suite (1 run) + gate, 4/8 users, WARM-table TTFT 9K/32K (no cache drop).
# One line each in logs/sweep5.tsv. SUITE=0 skips the suite; USERS / TTFT override the lists.
cd ~/tf-speedrun
B=http://127.0.0.1:8055
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
for spec in "$@"; do
  L=${spec%%:*}; rest=${spec#*:}; envs=${rest%%;*}; flags=""; [[ "$rest" == *";"* ]] && flags=${rest#*;}
  (
    for kv in ${envs//,/ }; do [ -n "$kv" ] && export "$kv"; done
    echo "=== $(date -u +%T) $L [$envs] [$flags]"
    CONTEXT=${CTX:-65536} ./tf.sh start $L ${MODE:-dflash2} $flags | grep -E "READY|EXITED|TIMEOUT|cannot|refus|error|streams" | cut -c1-250
    if curl -fsS $B/v1/models >/dev/null 2>&1; then
      sleep 20
      if [ "${SUITE:-1}" = 1 ]; then
        python3 run_suite.py $B serve $L greedy 2>&1 | grep -E "MEAN|pass=False|HTTP" | cut -c1-200
        python3 compare.py raw/suite_tfplain_greedy.json raw/suite_${L}_greedy.json | tail -1
      fi
      python3 perf.py $B serve $L --ttft "${TTFT-9000,32000}" --users "${USERS-4,8}" --runs 1 --no-drop 2>&1 | grep -E "^\{"
      [ "${SUITE:-1}" = 1 ] && python3 line.py $L "$envs $flags" | tee -a logs/sweep5.tsv
      grep " $L " logs/guard.log | tail -1
    else
      echo "$L	FAILED	$envs $flags" | tee -a logs/sweep5.tsv
    fi
  )
done
echo SWEEP5 DONE
