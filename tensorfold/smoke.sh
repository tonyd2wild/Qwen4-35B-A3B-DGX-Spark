#!/usr/bin/env bash
# Smoke test of the two launch scripts, then hand the box back to vLLM and check :8000 answers.
cd ~/tf-speedrun
ask() { curl -fsS -m 120 "$1/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$2\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23? Reply with only the number.\"}],\"max_tokens\":16,\"temperature\":0,\"reasoning_effort\":\"none\"}" \
  | python3 -c 'import json,sys; print("reply:", json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'; }
systemctl --user stop qwen4-vllm; sleep 3
for s in serve_fast serve_best; do
  echo "=== $(date -u +%T) best/$s.sh"
  best/$s.sh start | grep -E "READY|EXITED|TIMEOUT|running" | cut -c1-200
  ask http://127.0.0.1:8055 serve
  grep -E "^TF_|serving" logs/serve_${s#serve_}.log | cut -c1-160 | head -6
  best/$s.sh stop
done
echo "=== $(date -u +%T) restoring vLLM"
systemctl --user start qwen4-vllm
for _ in $(seq 1 120); do curl -fsS -m 5 http://SPARK_IP:8000/v1/models >/dev/null 2>&1 && break; sleep 5; done
echo "vLLM up $(date -u +%T): $(systemctl --user is-active qwen4-vllm)"
ask http://SPARK_IP:8000 qwen4-35b-a3b-nvfp4
pgrep -f "bin/tensorfold-native serve" >/dev/null && echo "TF STILL RUNNING" || echo "TF stopped"
echo SMOKE DONE
