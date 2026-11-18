#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/fuzz/misuse.sh <build dir> <out dir> [fast|full] [target...]
# The misuse fuzzer (tools/fuzz/misuse.php): its cases on each target (default: the reference backend, each device of the ggml plugin, and pjrt when
# SKEIN_PJRT_PLUGIN names XLA's plugin), each target in a child process under a memory cap (MEM, default 8G: systemd-run where there is systemd, else its resident size watched, macOS)
# with a time limit per case (CASE_TIMEOUT, default 120 s). A process that dies in a case is recorded as that case's crash (a sanitizer report when
# its stderr has one, a PHP fatal error when it says so) and one that runs a case past the limit as a hang; the run goes on after it. Then the
# report (exit status 1: a bug). ASAN=<build dir of tools/asan.sh>: the reference target with that build, AddressSanitizer preloaded (halts at
# the first report). MISUSE_SEED: the seed.
b=$1 out=$2 set=${3:-fast}; shift 3 2>/dev/null
here=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
export SKEIN_PROFILE=none TF_CPP_MIN_LOG_LEVEL=3 GGML_NO_BACKTRACE=1 SKEIN_STD=${SKEIN_STD:-$here/bindings/php/skein-std}
ggml=$b/cmake/plugins/ggml/libskein-backend-ggml.so
pjrt=$b/cmake/plugins/pjrt/libskein-backend-pjrt.so
php="${PHP:-php} -n -d memory_limit=2G"
for e in intl mbstring; do ${PHP:-php} -n -m | grep -qx "$e" || php="$php -d extension=$e"; done
targets=("$@")
if [ ${#targets[@]} = 0 ]; then
	targets=(reference)
	[ -f "$ggml" ] && targets+=($(SKEIN_PLUGIN_PATH=$ggml $php -d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so -r 'echo implode(" ", Skein\backends()["ggml"] ?? []);' 2>/dev/null))
	[ -f "$SKEIN_PJRT_PLUGIN" ] && [ -f "$pjrt" ] && targets+=(pjrt)
fi

mtime="stat -c %Y"; stat -c %Y / >/dev/null 2>&1 || mtime="stat -f %m"   # (GNU, BSD)
m=${MEM:-8G}; case $m in *[Mm]) memk=$(( ${m%[Mm]} * 1024 ));; *) memk=$(( ${m%[Gg]} * 1024 * 1024 ));; esac   # (KB)
sid=(setsid); command -v setsid >/dev/null || sid=(perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV or die "$ARGV[0]: $!"')   # (macOS has no setsid(1))
# one target: the worker again after each case that kills it or hangs, until it says it is done
run_target() {
	local t=$1 tb=$b plug=$ggml pre=() name=${1//[^A-Za-z0-9_]/_} n=0
	[ "$t" = pjrt ] && plug=$pjrt
	if [ "$t" = reference ] && [ -n "$ASAN" ]; then tb=$ASAN; plug=; fi
	local cmd=($php -d extension=$tb/buffers/modules/buffers.so -d extension=$tb/php/modules/skein.so "$here/tools/fuzz/misuse.php" run "$out" "$t" "$set")
	command -v systemd-run >/dev/null && pre=(systemd-run --user --scope -q -p MemoryMax=${MEM:-8G} -p MemorySwapMax=0)
	while [ $n -lt 2000 ]; do
		n=$((n + 1))
		(
			[ "$t" = pjrt ] && { unset LD_LIBRARY_PATH; . "$here/tools/cuda-env.sh" "${SKEIN_PJRT_PLUGIN%/jax_plugins/*}" >/dev/null; }
			if [ "$t" = reference ] && [ -n "$ASAN" ]; then
				export USE_ZEND_ALLOC=0 ZEND_DONT_UNLOAD_MODULES=1 ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:detect_odr_violation=0:protect_shadow_gap=0:allocator_may_return_null=1" UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
				export LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)"
			fi
			SKEIN_PLUGIN_PATH=$plug exec "${sid[@]}" "${pre[@]}" "${cmd[@]}"
		) > "$out/$name.stdout" 2> "$out/$name.stderr" &
		local pid=$! hung= big=
		while kill -0 $pid 2>/dev/null; do
			sleep 0.2
			if [ ${#pre[@]} = 0 ]; then   # (no systemd, macOS: the cap kept here, by the worker's resident size)
				local rss=$(ps -o rss= -p $pid 2>/dev/null | tr -d ' ')
				if [ -n "$rss" ] && [ "$rss" -gt $memk ]; then big=1; pkill -9 -s $(ps -o sid= -p $pid 2>/dev/null | tr -d ' ') 2>/dev/null; kill -9 $pid 2>/dev/null; break; fi
			fi
			local m=$($mtime "$out/$name.current" 2>/dev/null)
			if [ -n "$m" ] && [ $(( $(date +%s) - m )) -gt ${CASE_TIMEOUT:-120} ]; then
				hung=1; pkill -9 -s $(ps -o sid= -p $pid 2>/dev/null | tr -d ' ') 2>/dev/null; kill -9 $pid 2>/dev/null; break
			fi
		done
		wait $pid 2>/dev/null; local rc=$?
		grep -qx done "$out/$name.stdout" && break
		if [ -f "$out/$name.current" ]; then
			local id=$(cat "$out/$name.current") st=crash msg
			msg=$(grep -E "AddressSanitizer|runtime error:|LeakSanitizer|PHP Fatal error|Fatal error:|GGML_ASSERT|ggml_abort|Assertion|terminate called|Segmentation|CUDA error|error:" "$out/$name.stderr" "$out/$name.stdout" | head -3 | cut -c1-300 | tr '\n"\\' '   ')
			[ -n "$hung" ] && st=hang
			[ -n "$big" ] && msg="more than MEM (${MEM:-8G}) resident; $msg"
			grep -qE "AddressSanitizer|runtime error:" "$out/$name.stderr" && st=sanitizer
			[ -z "$hung" ] && grep -qE "Fatal error" "$out/$name.stderr" "$out/$name.stdout" && st=fatal
			echo "{\"id\": $id, \"status\": \"$st\", \"msg\": \"exit $rc: $msg\"}" >> "$out/$name.jsonl"
			cp "$out/$name.stderr" "$out/$name.$id.stderr"
			rm -f "$out/$name.current"
		else
			echo "misuse: $t: the worker ended (exit $rc) outside a case: $(tail -3 "$out/$name.stderr")" >&2; break
		fi
	done
}
for t in "${targets[@]}"; do run_target "$t"; done
${PHP:-php} -n -d memory_limit=2G -d extension=$b/buffers/modules/buffers.so -d extension=$b/php/modules/skein.so "$here/tools/fuzz/misuse.php" report "$out" "$set"
