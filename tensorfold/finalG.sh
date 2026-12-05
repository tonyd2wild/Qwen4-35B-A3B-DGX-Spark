#!/usr/bin/env bash
# Where does the hybrid's arithmetic loss come from? Inputs-only vs outputs-only attention conversion:
# suite speed + 400-item arithmetic each. Then hand the box back to vLLM and check it answers.
cd ~/tf-speedrun
B=http://127.0.0.1:8055
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
nice -n 10 ~/qwen4/venv/bin/python mx8_convert.py ~/tf-keys/models/serve ~/tf-speedrun/models/serve-mx8in --in-only | grep converted
nice -n 10 ~/qwen4/venv/bin/python mx8_convert.py ~/tf-keys/models/serve ~/tf-speedrun/models/serve-mx8out --out-only | grep converted
systemctl --user stop qwen4-vllm; sleep 3
for v in in out; do
  echo "=== $(date -u +%T) attention ${v}puts only"
  MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8$v ./tf.sh start mx8$v dflash2 | grep -E "READY|EXITED|streams" | cut -c1-200; sleep 20
  python3 run_suite.py $B serve mx8$v greedy 2>&1 | grep -E "MEAN|HTTP"
  python3 line.py mx8$v "attention ${v}puts only" | cut -c1-170
  python3 diverge.py raw/suite_tfplain_greedy.json raw/suite_mx8${v}_greedy.json | tail -1
  python3 arith.py $B serve mx8${v}400 400 none
done
./tf.sh stop
python3 mcnemar.py stock400 mx8in400; python3 mcnemar.py stock400 mx8out400; python3 mcnemar.py mx8400 mx8in400; python3 mcnemar.py mx8400 mx8out400
echo "=== $(date -u +%T) restoring vLLM"
systemctl --user start qwen4-vllm
for _ in $(seq 1 120); do curl -fsS -m 5 http://SPARK_IP:8000/v1/models >/dev/null 2>&1 && break; sleep 5; done
echo "vLLM up $(date -u +%T): $(systemctl --user is-active qwen4-vllm)"
curl -fsS -m 120 http://SPARK_IP:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"What is 17 * 23? Reply with only the number."}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import json,sys; print("vLLM reply:", json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'
pgrep -x tensorfold-nati >/dev/null && echo "TF STILL RUNNING" || echo "TF stopped"
echo FINALG DONE
