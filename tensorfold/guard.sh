#!/usr/bin/env bash
# Memory guard for tensorfold-native: MemFree<6G -> drop caches; MemAvailable<14G -> kill -9. Logs the low-water mark.
LOG=~/tf-speedrun/logs/guard.log; mina=999; L=${1:-run}
sleep 2
while pgrep -f "bin/tensorfold-native serve" >/dev/null; do
  read -r f a < <(awk '/^MemFree/{f=int($2/1048576)} /^MemAvailable/{a=int($2/1048576)} END{print f, a}' /proc/meminfo)
  if [ "$a" -lt "$mina" ]; then mina=$a; echo "$(date -u +%T) $L minAvail=${a}G free=${f}G" >> $LOG; fi
  [ "$f" -lt 6 ] && sudo -n sh -c "sync; echo 1 > /proc/sys/vm/drop_caches"
  if [ "$a" -lt 14 ]; then echo "$(date -u +%T) $L LOW avail=${a}G -> kill tensorfold" >> $LOG; pkill -9 -f "bin/tensorfold-native serve"; fi
  sleep 0.5
done
echo "$(date -u +%T) $L guard exit (min ${mina}G)" >> $LOG
