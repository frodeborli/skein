#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# vram.sh <out.peak> <command ...>: runs the command while nvidia-smi samples the GPU's used memory every 100 ms; writes the peak (MiB, the whole GPU:
# the same measure for every contender, the idle baseline subtracted) to <out.peak>
out=$1; shift
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
f=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -lms 100 > "$f" &
p=$!
"$@"; rc=$?
kill $p
echo $(( $(sort -n "$f" | tail -1) - base )) > "$out"
rm -f "$f"
exit $rc
