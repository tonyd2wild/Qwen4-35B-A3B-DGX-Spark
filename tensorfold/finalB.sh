#!/usr/bin/env bash
# Final validation of the MXFP8 dense hybrid: quality exam vs the stock checkpoint, 262K suite x3, sampled, users, TTFT,
# needles, grammar, and DFlash2-vs-plain losslessness on the hybrid itself. EXTRA="K=V K=V" adds knobs.
cd ~/tf-speedrun
B=http://127.0.0.1:8055
MX=$HOME/tf-speedrun/models/serve-mx8
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
for kv in ${EXTRA:-}; do export "$kv"; done
echo "=== $(date -u +%T) stock quality reference [${EXTRA:-}]"
./tf.sh start qstock dflash2 | grep -E "READY|EXITED"; sleep 20
python3 quality.py $B serve stock
echo "=== $(date -u +%T) mx8 262K"
MODEL_DIR=$MX CONTEXT=262144 ./tf.sh start mx8f dflash2 | grep -E "READY|EXITED|streams" | cut -c1-260; sleep 20
python3 run_suite.py $B serve mx8f greedy --runs 3 2>&1 | grep -E "MEAN|pass=False|HTTP"
python3 diverge.py raw/suite_tfplain_greedy.json raw/suite_mx8f_greedy.json | tail -1
python3 runs.py mx8f
python3 quality.py $B serve mx8
python3 quality.py --cmp stock mx8
python3 run_suite.py $B serve mx8f sampled 2>&1 | grep -E "MEAN|pass=False|HTTP"
python3 perf.py $B serve mx8f --users 1,2,4,8 --runs 3 --ttft 200,2000,9000,32000 --needle 32000,128000 --needle-reps 3 --no-drop 2>&1 | grep -E "^\{" | cut -c1-300
echo "--- grammar"
python3 run_suite.py $B serve mx8f greedy --rf --ids JSON --tag rf --runs 2 2>&1 | grep -E "MEAN|HTTP" | cut -c1-220
python3 gram.py $B serve
grep " mx8f " logs/guard.log | tail -1
echo "=== $(date -u +%T) mx8 plain (speculation lossless on the hybrid?)"
MODEL_DIR=$MX ./tf.sh start mx8plain plain | grep -E "READY|EXITED"; sleep 20
IDS=code_py,math_shop,json_order,json_meeting,chat_short,tool_weather,prose_gpu
python3 run_suite.py $B serve mx8plain greedy --ids $IDS 2>&1 | grep -E "MEAN|HTTP"
python3 compare.py raw/suite_mx8plain_greedy.json raw/suite_mx8f_greedy.json | tail -1
echo FINALB DONE
