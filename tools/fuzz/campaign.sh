#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/fuzz/campaign.sh <build dir> <first seed> <last seed> [cases per seed] - runs the NumPy fuzz for each seed (in parallel, nproc/2 at
# a time), prints each seed's summary line and the total. Environment variables (FUZZ_INTO, FUZZ_ASYNC, BG_BACKEND, BG_OPTS, ...) pass through.
b=$1 first=$2 last=$3 n=${4:-2000}
here=$(cd "$(dirname "$0")" && pwd)
par=$(( $(nproc) / 2 ))
out=$(mktemp -d)
seq "$first" "$last" | xargs -P "$par" -I{} sh -c "setsid timeout -k 10 1800 '$here/run-fuzz.sh' $n {} '$b/buffers/modules/buffers.so' '$b/php/modules/skein.so' > '$out/{}.log' 2>&1"
fails=0 cases=0
for s in $(seq "$first" "$last"); do
  line=$(grep -E '^[0-9]+ cases' "$out/$s.log" || echo "seed $s: no summary: $(tail -3 "$out/$s.log")")
  echo "$line"
  f=$(echo "$line" | sed -n 's/.*, \([0-9]*\) failures.*/\1/p'); c=$(echo "$line" | sed -n 's/^\([0-9]*\) cases.*/\1/p')
  fails=$((fails + ${f:-1})); cases=$((cases + ${c:-0}))
  [ "${f:-1}" != 0 ] && grep -E '^CASE' "$out/$s.log" | head -5
done
echo "TOTAL: $cases cases, $fails failures (logs in $out)"
