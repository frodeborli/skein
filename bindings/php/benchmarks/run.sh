#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: benchmarks/run.sh [path/to/buffers.so path/to/buffers_graph.so [path/to/buffers_graph_test.so]] [section]
# Runs bench.php twice - interpreter and tracing JIT - and prints both side by side.
# The JIT run is only meaningful if opcache's jit buffer shows that code was compiled (reported at the end).
# (opcache.file_update_protection=0: by default opcache refuses to compile files younger than 2 s, silently.)
set -e
here=$(cd "$(dirname "$0")" && pwd)
php=${PHP:-php}
b=${1:-/tmp/bgraph-build-default/buffers/modules/buffers.so}
g=${2:-/tmp/bgraph-build-default/graph/modules/buffers_graph.so}
t=${3:-}
section=${4:-all}
opc=""; $php -n -m | grep -q "Zend OPcache" || opc="-d zend_extension=opcache"   # built in since PHP 8.5
exts="-d extension=$b -d extension=$g"
[ -n "$t" ] && exts="$exts -d extension=$t"
common="-n -d memory_limit=-1 $exts $opc -d zend.assertions=-1 -d opcache.enable_cli=1 -d opcache.file_update_protection=0"
tmp=$(mktemp -d)
$php $common -d opcache.jit=off "$here/bench.php" "$section" > "$tmp/interp.tsv" 2>/dev/null
$php $common -d opcache.jit=tracing -d opcache.jit_buffer_size=128M "$here/bench.php" "$section" > "$tmp/jit.tsv" 2>"$tmp/jit.err"
echo "== $($php -r 'echo PHP_VERSION, PHP_ZTS ? " ZTS" : " NTS";'): ns per operation (best of 15), lower is better"
awk -F'\t' 'FNR==NR { i[$1]=$2; if (!($1 in order)) { order[$1]=++n; names[n]=$1 } next } { j[$1]=$2 } END {
  for (k=1;k<=n;k++) { nm=names[k]; if (nm == "jit_buffer_used") continue; printf "%-58s interpreter %9.1f   JIT %9.1f\n", nm, i[nm], j[nm] } }' "$tmp/interp.tsv" "$tmp/jit.tsv"
cat "$tmp/jit.err" | grep -E "jit buffer" || true
rm -rf "$tmp"
