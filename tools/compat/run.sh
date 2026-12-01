#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# The compatibility survey: exports every architecture of export.py (in parallel, one process each) and runs run.php over them.
# usage: tools/compat/run.sh <build dir of tools/build.sh> <out dir> [arch ...]
#   PYTHON  a Python with tools/compat/requirements.txt (default: python3)
#   NUMA    the numactl prefix (default: none; e.g. "numactl --cpunodebind=1 --membind=1")
#   JOBS    parallel exports (default 6); EXPORT=0 reuses the exports in <out dir>
# Exit status: run.php's (1 when a check that expect.json says passes does not).
set -e
here=$(cd "$(dirname "$0")" && pwd)
build=${1:?usage: run.sh <build dir> <out dir> [arch ...]}; out=${2:?usage: run.sh <build dir> <out dir> [arch ...]}; shift 2
py=${PYTHON:-python3}
mkdir -p "$out"
if [ "${EXPORT:-1}" != 0 ]; then
    # (the default: every arch, the scaling runs expect.json records (<arch>@<n>: the same arch over n tokens) and the tokenizers)
    archs=${*:-$($py -c "import sys, json; sys.path.insert(0, '$here'); import export; print(' '.join(list(export.ARCHS) + sorted({k.split('.')[0] for k in json.load(open('$here/expect.json')) if '@' in k.split('.')[0]})))" 2>/dev/null) --tokenizers}
    # (from an empty directory: the exporter imports no stray module)
    (cd "$out" && printf '%s\n' $archs | OMP_NUM_THREADS=4 xargs -P "${JOBS:-6}" -I{} sh -c "$NUMA $py -I '$here/export.py' '$out' {} > '$out/{}.export.log' 2>&1; grep -E '^[a-z0-9_]+: |^tokenizer ' '$out/{}.export.log' || echo '{}: exporter crashed (see $out/{}.export.log)'")
fi
SKEIN_PLUGIN_PATH=$build/cmake/plugins/ggml/libskein-backend-ggml.so CUDA_VISIBLE_DEVICES= \
    $NUMA php -d memory_limit=-1 -d extension="$build/buffers/modules/buffers.so" -d extension="$build/php/modules/skein.so" "$here/run.php" "$out" "$@"
