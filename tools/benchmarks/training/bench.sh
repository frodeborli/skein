#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# bench.sh <label> skein|torch <args...>: one run under the GPU lock with the run caps; the card's memory sampled every 100 ms, peak - idle printed
R=${OUT:-/home-lvm/frode/skein/runs/widen/r5}; L=$1; shift; who=$1; shift
mkdir -p $R/m
. /home-lvm/frode/skein/runs/r5/env.sh >/dev/null
B=${BUILD:-/home-lvm/frode/skein/build/widen}
export SKEIN_STD=${STD:-/home-lvm/frode/skein/widen/bindings/php/skein-std} SKEIN_PROFILE=none SKEIN_PLUGIN_PATH=$B/cmake/plugins/ggml/libskein-backend-ggml.so
. /home-lvm/frode/skein/wip/tools/cuda-env.sh "$HOME/vllm-env/lib/python3.12/site-packages" >/dev/null 2>&1
exec 9>/home-lvm/frode/skein/runs/gpu.lock; flock 9
idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -lms 100 > $R/m/$L.mem & S=$!
if [ $who = skein ]; then
  setsid -w timeout -k 10 ${RUN_LIMIT:-1500} systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 numactl --cpunodebind=0 --membind=0 \
    php -n -d memory_limit=-1 -d extension=intl -d extension=mbstring -d extension=$B/buffers/modules/buffers.so -d extension=$B/php/modules/skein.so "$@" > $R/m/$L.log 2>&1
else
  setsid -w timeout -k 10 ${RUN_LIMIT:-1500} systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 numactl --cpunodebind=0 --membind=0 \
    $HOME/vllm-env/bin/python "$@" > $R/m/$L.log 2>&1
fi
rc=$?; kill $S
peak=$(sort -n $R/m/$L.mem | tail -1)
echo "$L exit $rc | $(grep -E '^(skein|torch)' $R/m/$L.log | tail -1) | card peak $((peak - idle)) MiB over idle"
