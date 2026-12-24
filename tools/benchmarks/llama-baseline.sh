#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# llama-baseline.sh <llama.cpp bin dir> <out dir> <device name, e.g. CUDA0> <name:gguf> ...: llama.cpp's figures for the suite's models with the suite's
# protocol (llama-batched-bench -npp 128 -ntg 128 -npl 1,8,32; llama-bench -p 512,4096), 3 runs each; the raw lines go to <out dir>/<name>.raw (suite.php addbase stores them).
# The caller wraps it in the machine's GPU guard.
bin=$1 out=$2 dev=$3; shift 3; here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"
for spec in "$@"; do
	n=${spec%%:*}; f=${spec#*:}; : > "$out/$n.raw"
	for r in 1 2 3; do
		$bin/llama-batched-bench -m "$f" -dev $dev -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,8,32 2>/dev/null | grep -E '^\|' > "$out/$n.b.$r"
		$bin/llama-bench -m "$f" -dev $dev -ngl 99 -fa 1 -p 512,4096 -n 0 -r 1 -o jsonl 2>/dev/null > "$out/$n.p.$r"
		php "$here/suite.php" parse llama-batched "$out/$n.b.$r" $n >> "$out/$n.raw"; php "$here/suite.php" parse llama-bench "$out/$n.p.$r" $n >> "$out/$n.raw"
	done
done
