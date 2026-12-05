#!/usr/bin/env bash
# stop any running sweep and its children (not the server guard)
for p in $(pgrep -f 'sweep[0-9]\.sh|run_suite\.py|perf\.py|pcache\.py'); do kill $p 2>/dev/null; done
sleep 1; ~/tf-speedrun/tf.sh stop
