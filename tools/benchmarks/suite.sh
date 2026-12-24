#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# suite.sh <3090|black|mac> [only <name>...]: the standard benchmark run of one machine (docs/benchmarks/history.md). Every figure 3 times (REPS), median and spread
# appended to /home-lvm/frode/skein/runs/bench/history.jsonl by suite.php; competitors' stored figures are in runs/bench/baselines.json.
# The set is fixed (changing it breaks the history: record the change in runs/bench/STATE.md). Names: decode (Skein decode and prefill of the GGUF/BF16 models),
# train (SmolLM2, ResNet-50, ViT-B/16), split (the capped two-device training step), attention (the attention microbenchmark).
# The run refuses to measure unless the build under test is main's head (or $COMMIT), built from exactly that commit with no changes, and every process
# loaded its libraries from that build: the checks cannot be skipped. Env: COMMIT, REPS (3), BUILD (build dir), OUT (scratch).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); W=$(cd "$HERE/../.." && pwd)
M=${1:?machine: 3090|black|mac}; shift
[ "${1:-}" = only ] && { shift; ONLY=" $* "; } || ONLY=""
REPS=${REPS:-3}; RUN=${RUN:-$(date +%Y%m%dT%H%M%S)}
BD=${BENCH_DIR:-/home-lvm/frode/skein/runs/bench}
die() { echo "suite: $*" >&2; exit 1; }
want() { [ -z "$ONLY" ] || [[ "$ONLY" == *" $1 "* ]]; }

# ---- the machine ----
case $M in
3090)
	MODELS=$HOME/models; LOCK=/home-lvm/frode/skein/runs/gpu.lock; BUILD=${BUILD:-/home-lvm/frode/skein/build/bench}
	CACHE=/home-lvm/frode/cache/skein-bench; OUT=${OUT:-/home-lvm/frode/skein/runs/bench/out/$RUN}; PHPBIN=php
	LLAMA=/home-lvm/frode/bench-llama/build/bin
	DEVICE="$(nvidia-smi --query-gpu=name --format=csv,noheader) (ggml-cuda:0)"; DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
	MAINHEAD=$(git -C /home-lvm/frode/skein/wip rev-parse HEAD)
	PHPX="-n -d memory_limit=-1 -d extension=intl -d extension=mbstring"
	launch() {   # launch <secs> <command...>: the GPU lock, 40G cap, a session of its own, NUMA node 0
		local s=$1; shift
		if [ -n "${LOCKED:-}" ]; then systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 setsid -w timeout -k 10 $s numactl --cpunodebind=0 --membind=0 "$@"; return; fi
		flock $LOCK systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 setsid -w timeout -k 10 $s numactl --cpunodebind=0 --membind=0 "$@"; }
	ALLOWED="/home-lvm/frode/skein/third_party/ggml-build-rpc/bin /home-lvm/frode/skein/build/ggml-cpu-only/bin"
	SKEIN_DEVICE=ggml-cuda:0
	DECODE_DEFAULT="llama31-8b-q4km:$MODELS/llama31-8b-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf:llama31-8b qwen3-8b-q4km:$MODELS/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf:qwen3-8b llama31-8b-bf16:$MODELS/llama31-8b-bf16:llama31-8b"
	;;
black)
	MODELS=$HOME/skein-bench/models; BUILD=${BUILD:-$HOME/skein-bench/build}; CACHE=$HOME/skein-bench/cache; OUT=${OUT:-$HOME/skein-bench/out/$RUN}; PHPBIN=php8.4
	LLAMA=$HOME/skein-bench/llama/build/bin
	DEVICE="$(python3 ~/skein-rpc/cumem.py >/dev/null 2>&1; echo 'NVIDIA RTX PRO 6000 Blackwell (ggml-cuda:0)')"; DRIVER=$(cat /proc/driver/nvidia/version | head -1 | sed -E 's/.*Module +([0-9.]+).*/\1/')
	MAINHEAD=${MAINHEAD:-$COMMIT}
	PHPX="-n -d memory_limit=-1 -d extension=ctype -d extension=iconv"
	launch() { local s=$1; shift; ~/skein-rpc/run-guarded.sh $s "$@"; }
	ALLOWED="$HOME/skein-bench/ggml-pin/build/bin /usr/local/cuda/lib64 /usr/local/cuda-13/lib64 /usr/local/cuda-13.1/lib64 /usr/lib/x86_64-linux-gnu"
	SKEIN_DEVICE=ggml-cuda:0
	DECODE_DEFAULT="llama31-8b-q4km:$MODELS/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf:llama31-8b qwen3-8b-q4km:$MODELS/Qwen3-8B-Q4_K_M.gguf:qwen3-8b qwen38-27b-q4km:$HOME/skein-rpc/models/Qwen3.8-27B-Q4_K_M.gguf:qwen38-27b"
	;;
mac)
	MODELS=$HOME/skein-mac/bench/models; export PATH=/opt/homebrew/bin:$PATH; BUILD=${BUILD:-$HOME/skein-mac/bench/build}; CACHE=$HOME/skein-mac/bench/cache; OUT=${OUT:-$HOME/skein-mac/bench/out/$RUN}; PHPBIN=/opt/homebrew/opt/php/bin/php
	LLAMA=$HOME/skein-mac/llama.cpp/build-metal/bin
	DEVICE="Apple M4 (ggml-metal)"; DRIVER="macOS $(sw_vers -productVersion)"; MAINHEAD=${MAINHEAD:-$COMMIT}
	PHPX="-n -d memory_limit=-1"
	launch() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }
	ALLOWED="$HOME/skein-mac/bench/ggml-pin/build/bin /usr/lib /System /opt/homebrew"
	SKEIN_DEVICE=ggml-metal:0
	DECODE_DEFAULT="llama32-1b-q4km:$HOME/skein-mac/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf:llama31-8b"
	;;
*) die "unknown machine $M";;
esac
mkdir -p "$OUT" "$CACHE"
export BENCH_RUN=$RUN BENCH_MACHINE=$M BENCH_DEVICE="$DEVICE" BENCH_DRIVER="$DRIVER" BENCH_DIR=$BD

# ---- the freshness checks (1)-(3): the commit, the build's own record of its source, the libraries a process loaded ----
COMMIT=${COMMIT:-$MAINHEAD}
COMMIT=$(git -C "$W" rev-parse "$COMMIT^{commit}") || die "no such commit $COMMIT"
[ "$M" = 3090 ] && { git -C /home-lvm/frode/skein/wip merge-base --is-ancestor "$COMMIT" "$MAINHEAD" && [ "$COMMIT" != "$MAINHEAD" ] && die "the commit under test $COMMIT is behind main's head $MAINHEAD"; }
[ -z "$(git -C "$W" status --porcelain --untracked-files=no -- . ':(exclude)tools/benchmarks' ':(exclude)docs/benchmarks')" ] || die "the checkout $W has local changes to Skein"
git -C "$W" diff --quiet "$COMMIT" HEAD -- . ':(exclude)tools/benchmarks' ':(exclude)docs/benchmarks' || die "the checkout $W (HEAD $(git -C "$W" rev-parse --short HEAD)) differs from $COMMIT in Skein's code"
read -r BC BDIRTY < "$BUILD/SOURCE" || die "$BUILD has no SOURCE record: not built by the suite's build"
[ "$BC" = "$COMMIT" ] || die "the build $BUILD is from $BC, not $COMMIT"
[ "$BDIRTY" = 0 ] || die "the build $BUILD was made with $BDIRTY changed files"
GGMLPIN=$(sed -n 's/^GGML_COMMIT=\([0-9a-f]\{7\}\).*/\1/p' "$W/tools/pie/native.sh"); [ -n "$GGMLPIN" ] || die "no GGML_COMMIT in tools/pie/native.sh"
export BENCH_COMMIT=$COMMIT BENCH_DIRTY=$BDIRTY BENCH_GGML=$GGMLPIN
SKEIN_STD=$W/bindings/php/skein-std
export SKEIN_DEVICE SKEIN_STD SKEIN_PROFILE=none SKEIN_PLUGIN_PATH=$BUILD/cmake/plugins/ggml/libskein-backend-ggml.so
export SKEIN_CACHE_DIR=$CACHE/core SKEIN_STD_CACHE_DIR=$CACHE/std SKEIN_IREE_CACHE_DIR=$CACHE/iree
EXT="-d extension=$BUILD/buffers/modules/buffers.so -d extension=$BUILD/php/modules/skein.so -d auto_prepend_file=$HERE/maps.php"
LIBS=""
sk() {   # sk <secs> <log> <php args...>: one Skein process, then the check that it loaded the build's libraries and nothing else
	local s=$1 log=$2; shift 2; local maps=$log.maps; rm -f "$maps"
	BENCH_MAPS=$maps launch $s $PHPBIN $PHPX $EXT "$@" > "$log" 2> "$log.err"; local rc=$?
	[ -f "$maps" ] || { echo "suite: $log: no library record (rc $rc)" >&2; return 1; }
	LIBS=$($PHPBIN $HERE/suite.php maps "$maps" "$BUILD" $ALLOWED) || die "FRESHNESS CHECK FAILED in $log: not the build under test"
	# the ggml the tree pins (tools/pie/native.sh GGML_COMMIT): the loaded libggml-base must carry that commit
	local gb; gb=$(printf '%s\n' $LIBS | grep -m1 'libggml-base')
	[ -n "$gb" ] && grep -aq "$GGMLPIN" "$gb" || die "FRESHNESS CHECK FAILED in $log: the ggml loaded ($gb) is not the tree's pin ${GGMLPIN}"
	return $rc
}
BENCH_LIBS=""
# preflight: a process that only loads the backends
echo '<?php Skein\backends(); echo "ok\n";' > "$OUT/pre.php"
sk 300 "$OUT/pre.log" "$OUT/pre.php" || die "preflight failed: $(tail -3 "$OUT/pre.log.err")"
grep -q ok "$OUT/pre.log" || die "preflight did not run"
export BENCH_LIBS="$LIBS"
echo "suite $M run $RUN: commit ${COMMIT:0:8}, build $BUILD (source record: $BC, $BDIRTY changed); loaded: $LIBS" | tee -a "$OUT/log"

RAW=$OUT/raw.jsonl; : > "$RAW"
# rep <benchmark> <kind> <log>: parse a log into raw lines
rep() { $PHPBIN $HERE/suite.php parse "$2" "$3" "$1" >> "$RAW"; }
S() { sk "$@"; local rc=$?; [ $rc = 0 ] || echo "suite: FAILED (rc $rc): ${*:2}" | tee -a "$OUT/log" >&2; return $rc; }

# ---- the stored competitors: re-measured only when the version or setup changed (3090: the driver; llama.cpp's commit) ----
if [ "$M" = 3090 ] && want baselines; then
	bdrv=$(jq -r '.environment["3090"].driver' $BD/baselines.json); blc=$(jq -r '.environment["3090"].llama_cpp_commit' $BD/baselines.json)
	lc=$(git -C /home-lvm/frode/bench-llama/src rev-parse --short=9 HEAD)
	if [ "$bdrv" != "$DRIVER" ] || [ "$blc" != "$lc" ]; then
		echo "suite: the stored llama.cpp figures are for driver $bdrv, commit $blc; now driver $DRIVER, commit $lc: re-measuring them" | tee -a "$OUT/log"
		RB=$OUT/rebase.jsonl; : > $RB
		for spec in "llama31-8b-q4km:$MODELS/llama31-8b-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" "qwen3-8b-q4km:$MODELS/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf" "llama31-8b-bf16:$MODELS/llama31-8b-bf16/llama31-8b-bf16.gguf"; do
			n=${spec%%:*}; f=${spec#*:}; [ -f $f ] || continue
			for r in $(seq $REPS); do
				launch 900 $LLAMA/llama-batched-bench -m $f -dev CUDA0 -ngl 99 -fa on -c 8192 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,8,32 2>/dev/null | grep -E '^\|' > $OUT/lc.$n.b.$r
				launch 900 $LLAMA/llama-bench -m $f -dev CUDA0 -ngl 99 -fa 1 -p 512,4096 -n 0 -r 1 -o jsonl 2>/dev/null > $OUT/lc.$n.p.$r
				$PHPBIN $HERE/suite.php parse llama-batched $OUT/lc.$n.b.$r $n >> $RB; $PHPBIN $HERE/suite.php parse llama-bench $OUT/lc.$n.p.$r $n >> $RB
			done
		done
		$PHPBIN $HERE/suite.php rebase $RB llama.cpp 3090 "driver $bdrv -> $DRIVER, llama.cpp $blc -> $lc" $DRIVER $lc
	fi
	for k in torch vllm; do :; done
	echo "suite: torch ${DRIVER:+(driver $DRIVER)} and vLLM figures are stored; re-measure by hand (tools/benchmarks/training/*.py, general/vllm_general.py) if their versions change" >> "$OUT/log"
fi

# ---- decode and prefill ----
GEN=$HERE/general/skein.php; PROMPTS=$BD/prompts
if want decode; then
	for spec in ${DECODE_MODELS:-$DECODE_DEFAULT}; do
		IFS=: read -r name path pr <<< "$spec"; [ -e "$path" ] || { echo "suite: $name: $path missing, skipped" | tee -a "$OUT/log"; continue; }
		for r in $(seq $REPS); do
			t0=$(date +%s); S 1500 "$OUT/$name.batch.$r" $GEN batch $path $PROMPTS/$pr.json ${BATCHES:-1,8,32} && rep $name batch "$OUT/$name.batch.$r"
			[ $r = 1 ] && echo "{\"benchmark\":\"$name\",\"metric\":\"first_process_wall_s\",\"value\":$(( $(date +%s) - t0 )),\"unit\":\"s\"}" >> "$RAW"
			for n in 512 4096; do S 900 "$OUT/$name.prefill$n.$r" $GEN prefill $path $PROMPTS/$pr.json $n && rep $name prefill "$OUT/$name.prefill$n.$r"; done
		done
	done
fi

# ---- training ----
TB=4; TT=1024; [ $M = mac ] && TT=256
TR=$HERE/training
if want train; then
	for r in $(seq $REPS); do
		[ -d $MODELS/smollm2-135m ] && DEV=$SKEIN_DEVICE S 900 "$OUT/smollm2-bf16.$r" $TR/lm.php $MODELS/smollm2-135m $TB $TT BFloat16 off 10 full && rep smollm2-135m-bf16-b${TB}t${TT} train-lm "$OUT/smollm2-bf16.$r"
		[ $M = mac ] && continue
		for v in resnet50 vitb16; do S 900 "$OUT/$v.$r" $TR/vision.php $v 32 10 && rep $v-b32 train-vision "$OUT/$v.$r"; done
	done
fi
# the capped split training step (the compiler's ck.php): two devices, the card capped at 12 GB, qwen3-0.6b, 2048 tokens
if want split && [ "$M" = 3090 ]; then
	for r in $(seq $REPS); do
		CAPS=12G,40G DEVS=ggml:ggml-cuda:0,ggml:ggml-cpu:0 S 1500 "$OUT/split.$r" $TR/ck.php $MODELS/qwen3-0.6b 2048 6 && rep qwen3-0.6b-split-cap12g-t2048 ck "$OUT/split.$r"
	done
fi

# ---- the attention microbenchmark: ggml's attention against the standard library's flashAttention / flashDecoding, timed by the plan on the device ----
if want attention; then
	devs=$($PHPBIN $PHPX $EXT -r 'foreach (Skein\backends()["ggml"] ?? [] as $d) echo $d, "\n";' 2>/dev/null | grep -E '^ggml-(cuda|vulkan|metal)' | awk -F: '!s[$1]++')
	[ $M = 3090 ] && { exec 8> $LOCK; flock 8; LOCKED=1; }   # (the whole microbenchmark under one hold of the lock: short runs, and the others' long queue would starve each of them)
	for dev in $devs; do
		kind=${dev%%:*}; kind=${kind#ggml-}
		for r in $(seq $REPS); do
			SKEIN_VULKAN_KERNELS=1 SKEIN_TIMING=1 SKEIN_KERNEL_NOCACHE=1 S 600 "$OUT/attn-$kind.$r" $HERE/attention.php $dev 100:100,500:500,1000:1000,1:4001
			cp "$OUT/attn-$kind.$r.err" "$OUT/attn-$kind.$r.txt"; rep attention-$kind attention "$OUT/attn-$kind.$r.txt"
		done
	done
	[ $M = 3090 ] && { LOCKED=; flock -u 8; }
fi

if [ -n "${RAW_ONLY:-}" ]; then for v in $(compgen -v BENCH_); do printf 'export %s=%q\n' $v "${!v}"; done > "$OUT/meta.env"; echo "suite $M run $RUN done (raw only): $(wc -l < "$RAW") figures, $OUT" | tee -a "$OUT/log"; exit 0; fi
$PHPBIN $HERE/suite.php append "$RAW" && echo "suite $M run $RUN done: $(wc -l < "$RAW") raw figures, $OUT" | tee -a "$OUT/log"
