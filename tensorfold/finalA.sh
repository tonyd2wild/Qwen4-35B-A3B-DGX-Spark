#!/usr/bin/env bash
# Warm-table best config at 262K (stock engine + grammar lib): first-pass and repeat suite, sampled, users, TTFT warm+cold,
# grammar (json_schema, tool_choice required), prompt cache on/off.
cd ~/tf-speedrun
./killsweeps.sh
B=http://127.0.0.1:8055
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
echo "=== $(date -u +%T) best2 262K"
CONTEXT=262144 ./tf.sh start best2 dflash2 | grep -E "READY|EXITED|streams|grammar" | cut -c1-260
sleep 20
python3 run_suite.py $B serve best2 greedy --runs 3 2>&1 | grep -E "MEAN|pass=False|HTTP"
python3 compare.py raw/suite_tfplain_greedy.json raw/suite_best2_greedy.json | tail -1
python3 runs.py best2
python3 run_suite.py $B serve best2 sampled 2>&1 | grep -E "MEAN|pass=False|HTTP"
python3 perf.py $B serve best2 --users 1,2,4,8 --runs 3 --ttft 200,2000,9000,32000 --no-drop 2>&1 | grep -E "^\{"
python3 perf.py $B serve best2_cold --users "" --runs 1 --ttft 9000,32000 2>&1 | grep -E "^\{"
echo "--- grammar"
python3 run_suite.py $B serve best2 greedy --rf --ids JSON --tag rf --runs 2 2>&1 | grep -E "JSON|MEAN|HTTP" | cut -c1-220
python3 gram.py $B serve
grep " best2 " logs/guard.log | tail -1
echo "--- prompt cache on (8 GiB) vs off, 65K"
PCACHE=8 ./tf.sh start pc8 dflash2 | grep -E "READY|EXITED|streams" | cut -c1-260; sleep 20
python3 pcache.py $B serve pc_on
./tf.sh start pc0 dflash2 | grep -E "READY|EXITED" ; sleep 20
python3 pcache.py $B serve pc_on_ref   # same label text in the doc? no: label differs only in the file name
python3 - <<'EOF'
import json,os
R=os.path.expanduser("~/tf-speedrun/raw/")
a=json.load(open(R+"pcache_pc_on.json")); b=json.load(open(R+"pcache_pc_on_ref.json"))
for k in ("q1_cold","q2_same_doc","q3_followup","q1_repeat"):
    print(k, "cache", a[k]["ttft_s"], "s (cached", a[k]["cached"], ") | no cache", b[k]["ttft_s"], "s")
EOF
echo FINALA DONE
