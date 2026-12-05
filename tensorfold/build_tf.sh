#!/usr/bin/env bash
# Build the current branch of ~/tf-speedrun/build-grammar/TensorFold into ~/tf-speedrun/tfbin-<name>/ (niced, memory-guarded).
#   build_tf.sh NAME      -> tfbin-NAME/bin/tensorfold-native + lib/libtfgrammar.so
set -uo pipefail
NAME=$1
cd ~/tf-speedrun/build-grammar/TensorFold
LOG=~/tf-speedrun/logs/build_$NAME.log
( while pgrep -f "zig build native" >/dev/null || sleep 3; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$a" -lt 14 ] && { echo "LOW MEM ${a}G: killing build" >> $LOG; pkill -f "zig build native"; break; }
    pgrep -f "zig build native" >/dev/null || break; sleep 2
  done ) &
t0=$(date +%s)
nice -n 15 env ZIG_GLOBAL_CACHE_DIR=$HOME/tf-speedrun/zig-global-cache ~/tools/zig-aarch64-linux-0.17.0/zig build native \
  -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dflashnext-shape=a3b --prefix zig-out-$NAME -j${JOBS:-8} > $LOG 2>&1
rc=$?
echo "BUILD $NAME rc=$rc $(( $(date +%s) - t0 ))s" | tee -a $LOG
[ $rc = 0 ] || { grep -E "error" $LOG | head -20; exit 1; }
mkdir -p ~/tf-speedrun/tfbin-$NAME/bin ~/tf-speedrun/tfbin-$NAME/lib
cp zig-out-$NAME/native/bin/tensorfold-native ~/tf-speedrun/tfbin-$NAME/bin/
cp ~/tf-speedrun/tfbin/lib/libtfgrammar.so ~/tf-speedrun/tfbin-$NAME/lib/ 2>/dev/null
sha256sum ~/tf-speedrun/tfbin-$NAME/bin/tensorfold-native | cut -c1-16
