#!/usr/bin/env bash
# exp.sh LABEL MODE [modes=greedy,sampled] [ids]   (TF_* env and CONTEXT pass through; extra serve flags in XFLAGS)
# Starts TF, runs the suite, gates greedy vs TF plain, leaves the server up.
set -u
cd ~/tf-speedrun
L=$1; MODE=$2; MODES=${3:-greedy,sampled}; IDS=${4:-}
echo "=== $(date -u +%T) $L mode=$MODE ctx=${CONTEXT:-65536} $(env | grep -E '^TF_' | tr '\n' ' ') ${XFLAGS:-}"
./tf.sh start $L $MODE ${XFLAGS:-} | grep -E "READY|EXITED|TIMEOUT|streams" | cut -c1-260 || exit 1
for m in ${MODES//,/ }; do
  python3 run_suite.py http://127.0.0.1:8055 serve $L $m ${IDS:+--ids $IDS} 2>&1 | grep -E "MEAN|pass=False|HTTP"
  python3 - $L $m <<'EOF'
import json,sys,statistics
d=json.load(open(f"raw/suite_{sys.argv[1]}_{sys.argv[2]}.json"))["prompts"]
by={}
for v in d.values(): by.setdefault(v["type"],[]).append(v)
print("  "+" | ".join(f"{t} {statistics.mean([x['decode_tok_s'] for x in vs if x['decode_tok_s']] or [0]):.1f}/{statistics.mean([x['tokens_per_round'] or 0 for x in vs]):.2f}" for t,vs in by.items()))
EOF
  [ $m = greedy ] && python3 compare.py raw/suite_tfplain_greedy.json raw/suite_${L}_greedy.json | tail -1
done
grep "$L" logs/guard.log | tail -1
