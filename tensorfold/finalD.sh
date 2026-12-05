#!/usr/bin/env bash
# After finalC: does the prompt cache cost decode speed? Hybrid, 65K, cache off (mbase in finalC) vs 8 GiB vs 8 GiB + lazy save.
cd ~/tf-speedrun
while ! grep -q "FINALC DONE" logs/finalC.out; do sleep 5; done
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8 USERS="" TTFT=""
./sweep5.sh "mpc8:PCACHE=8"
python3 pcache.py http://127.0.0.1:8055 serve mx8_pc8_65k
./sweep5.sh "mpc8lazy:PCACHE=8,TF_QWEN_LAZY_SAVE=1"
python3 pcache.py http://127.0.0.1:8055 serve mx8_pc8_lazy
python3 run_suite.py http://127.0.0.1:8055 serve mpc8lazy2 greedy 2>&1 | grep -E "MEAN|HTTP"
echo FINALD DONE
