#!/usr/bin/env bash
# Tighten the hybrid's arithmetic verdict: 400 items on stock, the full hybrid, and an attention-only hybrid (shared experts
# left BF16). Suite speed for the attention-only variant. Then hand the box back to vLLM and check it answers.
cd ~/tf-speedrun
B=http://127.0.0.1:8055
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
[ -f models/serve-mx8a/mx8-dense.safetensors ] || nice -n 10 ~/qwen4/venv/bin/python mx8_convert.py ~/tf-keys/models/serve ~/tf-speedrun/models/serve-mx8a | tail -3
systemctl --user stop qwen4-vllm; sleep 3
echo "=== $(date -u +%T) attention-only hybrid"
MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8a ./tf.sh start mx8a dflash2 | grep -E "READY|EXITED|streams" | cut -c1-200; sleep 20
python3 run_suite.py $B serve mx8a greedy 2>&1 | grep -E "MEAN|HTTP"
python3 line.py mx8a "attention-only hybrid" | cut -c1-170
python3 diverge.py raw/suite_tfplain_greedy.json raw/suite_mx8a_greedy.json | tail -1
python3 arith.py $B serve mx8a400 400 none
echo "=== $(date -u +%T) full hybrid"
MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8 ./tf.sh start mx8q dflash2 | grep -E "READY|EXITED"; sleep 20
python3 arith.py $B serve mx8400 400 none
echo "=== $(date -u +%T) stock"
./tf.sh start stockq dflash2 | grep -E "READY|EXITED"; sleep 20
python3 arith.py $B serve stock400 400 none
./tf.sh stop
python3 mcnemar.py stock400 mx8400; python3 mcnemar.py stock400 mx8a400; python3 mcnemar.py mx8400 mx8a400
echo "=== $(date -u +%T) restoring vLLM"
systemctl --user start qwen4-vllm
for _ in $(seq 1 120); do curl -fsS -m 5 http://SPARK_IP:8000/v1/models >/dev/null 2>&1 && break; sleep 5; done
echo "vLLM up $(date -u +%T): $(systemctl --user is-active qwen4-vllm)"
curl -fsS -m 120 http://SPARK_IP:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"What is 17 * 23? Reply with only the number."}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import json,sys; print("vLLM reply:", json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'
pgrep -f "bin/tensorfold-native serve" >/dev/null && echo "TF STILL RUNNING" || echo "TF stopped"
echo FINALF DONE
