#!/usr/bin/env bash
# Resolve E22's one failure: hybrid, thinking high, code_py with a 3000-token cap (x2 runs). Then restore vLLM.
cd ~/tf-speedrun
B=http://127.0.0.1:8055
export BIN=$HOME/tf-speedrun/tfbin/bin/tensorfold-native
export TF_DFLASH_GRAPH=1 TF_Q35_DFLASH_ABSORB_BATCH=1 TF_FLASHNEXT_CHUNK_SOLO=16384 TF_FLASHNEXT_TABLE_WARM=1
systemctl --user stop qwen4-vllm; sleep 3
echo "=== $(date -u +%T) hybrid, thinking high, code prompts, 3000-token cap"
MODEL_DIR=$HOME/tf-speedrun/models/serve-mx8 ./tf.sh start mx8t2 dflash2 | grep -E "READY|EXITED"; sleep 10
timeout 100 python3 run_suite.py $B serve mx8t2 greedy --effort high --ids code_py,code_rs --max-tokens 3000 --tag think2 2>&1 | grep -E "CODE|MEAN|HTTP" | cut -c1-200
./tf.sh stop
echo "=== $(date -u +%T) restoring vLLM"
systemctl --user start qwen4-vllm
for _ in $(seq 1 120); do curl -fsS -m 5 http://SPARK_IP:8000/v1/models >/dev/null 2>&1 && break; sleep 5; done
echo "vLLM up $(date -u +%T): $(systemctl --user is-active qwen4-vllm)"
curl -fsS -m 120 http://SPARK_IP:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-nvfp4","messages":[{"role":"user","content":"What is 17 * 23? Reply with only the number."}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import json,sys; print("vLLM reply:", json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'
pgrep -x tensorfold-nati >/dev/null && echo "TF STILL RUNNING" || echo "TF stopped"
echo FINALJ DONE
