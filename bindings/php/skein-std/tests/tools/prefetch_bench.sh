#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# prefetch_bench.sh <build dir> <model dir> <dolly .jsonl> [steps]: prefetch_bench.php with nvidia-smi sampling the GPU's utilisation every 50 ms;
# prints the mean busy fraction between the MARK lines of each mode
B=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
smi=$(mktemp); err=$(mktemp)
nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader,nounits -lms 50 -i 0 > "$smi" &
pid=$!
SKEIN_PLUGIN_PATH=$B/cmake/plugins/pjrt/libskein-backend-pjrt.so SKEIN_PROFILE=none TF_CPP_MIN_LOG_LEVEL=3 php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring \
  -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$here/prefetch_bench.php" "$@" 2> >(while read -r l; do echo "$(date +%Y/%m/%d\ %H:%M:%S.%3N) $l"; done > "$err")
kill $pid
cat "$err" | grep -v MARK
for mode in plain prefetch; do
  s=$(grep "MARK $mode start" "$err" | cut -c1-23); e=$(grep "MARK $mode end" "$err" | cut -c1-23)
  [ -n "$s" ] && awk -F', ' -v s="$s" -v e="$e" '{ t = substr($1, 1, 23) } t >= s && t <= e { n++; sum += $2 } END { if (n) printf "%s: GPU busy %.1f %% (%d samples)\n", "'$mode'", sum / n, n }' "$smi"
done
rm -f "$smi" "$err"
