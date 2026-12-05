#!/usr/bin/env bash
# After finalB: larger arithmetic exam on both checkpoints (thinking off x200, thinking high x40), prompt cache on the hybrid
# at 262K, then a short knob sweep on the hybrid (its dense GEMMs now run the FP8 "qmmf" kernels).
cd ~/tf-speedrun
while ! grep -q "FINALB DONE" logs/finalB.out; do sleep 5; done
B=http://127.0.0.1:8055
MX=$HOME/tf-speedrun/models/serve-mx8
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
echo "=== $(date -u +%T) mx8 262K + 8 GiB prompt cache"
MODEL_DIR=$MX CONTEXT=262144 PCACHE=8 ./tf.sh start mx8pc dflash2 | grep -E "READY|EXITED|streams" | cut -c1-260; sleep 20
python3 arith.py $B serve mx8 200 none
python3 arith.py $B serve mx8 40 high
python3 pcache.py $B serve mx8_pc8_262k
python3 run_suite.py $B serve mx8pc greedy 2>&1 | grep -E "MEAN|HTTP"
grep " mx8pc " logs/guard.log | tail -1
echo "=== $(date -u +%T) stock 65K"
./tf.sh start astock dflash2 | grep -E "READY|EXITED"; sleep 20
python3 arith.py $B serve stock 200 none
python3 arith.py $B serve stock 40 high
echo "=== $(date -u +%T) knob sweep on the hybrid"
MODEL_DIR=$MX USERS="" TTFT="" ./sweep5.sh "mbase:" "mhalfbn:TF_QMMF_HALF_BN=1" "mgroupproj:TF_Q35_GROUP_PROJ=1" "mpdl:TF_QWEN_PDL=1" "mw2:TF_QWEN_DECODE_W2=1"
echo FINALC DONE
