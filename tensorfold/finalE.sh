#!/usr/bin/env bash
# After finalD: do the two +0.5% knobs add up on the hybrid? Then leave the box clean: stop TF.
cd ~/tf-speedrun
while ! grep -q "FINALD DONE" logs/finalD.out; do sleep 5; done
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8 USERS="" TTFT=""
./sweep5.sh "mpdlw2:TF_QWEN_PDL=1,TF_QWEN_DECODE_W2=1"
python3 compare.py raw/suite_mbase_greedy.json raw/suite_mpdlw2_greedy.json | tail -1
python3 run_suite.py http://127.0.0.1:8055 serve mpdlw2b greedy 2>&1 | grep -E "MEAN|HTTP"; python3 line.py mpdlw2b "second pass" | cut -c1-120
./tf.sh stop
echo FINALE DONE
