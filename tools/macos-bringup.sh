#!/usr/bin/env bash
# macOS (Apple Silicon) bring-up of libskein + the ggml plugin on Metal + php-skein, then a token check and a speed comparison against llama.cpp's Metal build.
#
# usage: tools/macos-bringup.sh [stage ...]      stages, in order: check brew llama greedy patch core php tests tokens bench   (default: all of them)
#   env: SKEIN=~/skein  LLAMA=~/llama.cpp  BUFFERS_SRC=~/ext-buffers  MODELS=~/models  BUILD=~/skein-build  DTYPE=float32|float16  PHP_BIN=<dir with php, phpize, php-config>
#
# Assumes the source trees were copied to the Mac: ~/skein (the repo), ~/llama.cpp (upstream llama.cpp 1269cb1ff, ggml 0.18.0: the pin of plugins/ggml/NOTES.md), ~/ext-buffers
# (from ~/dev/frodeborli/ext-buffers), and the GGUF files in ~/models. Nothing here touches the Linux box.
#
# The blocker labels ([B1] etc.) refer to the macOS audit of 2026-11-07; the repo has the fixes (the `patch` stage is a no-op, kept so old command lines work).
# ONNX Runtime's plugin is off on macOS by default; tools/build.sh fails only on errors there (clang warns about SDK and PHP headers).
set -euo pipefail

SKEIN=${SKEIN:-$HOME/skein}
LLAMA=${LLAMA:-$HOME/llama.cpp}
BUFFERS_SRC=${BUFFERS_SRC:-$HOME/ext-buffers}
MODELS=${MODELS:-$HOME/models}
BUILD=${BUILD:-$HOME/skein-build}
DTYPE=${DTYPE:-float32}
JOBS=$(sysctl -n hw.ncpu)
BREW_PREFIX=$(brew --prefix 2>/dev/null || echo /opt/homebrew)
PHP_BIN=${PHP_BIN:-$BREW_PREFIX/opt/php/bin}
PHP=$PHP_BIN/php
METAL_BIN=$LLAMA/build-metal/bin
CPU_BIN=$LLAMA/build-cpu/bin
PLUGIN=$BUILD/cmake/plugins/ggml/libskein-backend-ggml.so      # CMake MODULE libraries are .so on macOS too (core/src/backend.cpp:95 matches that)
mkdir -p "$BUILD/shim"
printf '#!/bin/sh\nsysctl -n hw.ncpu\n' > "$BUILD/shim/nproc"; chmod +x "$BUILD/shim/nproc"   # tools/build.sh and others call nproc (absent on macOS)
export PATH="$BUILD/shim:$PATH"

say()  { printf '\n==== %s\n' "$*"; }
die()  { printf 'FAILED: %s\n' "$*" >&2; exit 1; }
# macOS has no timeout(1): perl alarm
with_timeout() { local s=$1; shift; perl -e 'alarm shift; exec @ARGV or die "exec: $!"' "$s" "$@"; }
first_model() { ls "$MODELS"/*.gguf 2>/dev/null | head -1; }

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_check() {
  say "check: machine, OS, toolchain  [facts for QUESTIONS.md]"
  [ "$(uname -m)" = arm64 ] || die "not Apple Silicon (uname -m = $(uname -m))"
  sw_vers
  echo "chip:  $(sysctl -n machdep.cpu.brand_string)"
  echo "cores: $(sysctl -n hw.ncpu) (perf $(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || echo ?), eff $(sysctl -n hw.perflevel1.logicalcpu 2>/dev/null || echo ?))"
  echo "RAM:   $(( $(sysctl -n hw.memsize) / 1073741824 )) GB; GPU wired limit iogpu.wired_limit_mb = $(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo n/a) (0 = default, about 2/3 to 3/4 of RAM)"
  xcode-select -p >/dev/null 2>&1 || die "Xcode Command Line Tools missing: run  xcode-select --install  (a GUI prompt: needs the console session, not ssh)"
  clang --version | head -1
  xcrun --find metal >/dev/null 2>&1 && echo "metal compiler: present (not needed: the metallib is embedded and compiled at run time)" || echo "metal compiler: absent (fine with GGML_METAL_EMBED_LIBRARY=ON)"
  command -v brew >/dev/null || echo "Homebrew: NOT installed (stage brew needs it; see QUESTIONS.md)"
  for d in "$SKEIN" "$LLAMA" "$BUFFERS_SRC"; do [ -d "$d" ] || die "missing tree: $d"; done
  [ -d "$SKEIN/bindings/php/skein-std/vendor" ] || echo "WARNING: $SKEIN/bindings/php/skein-std/vendor missing: skein-std needs its composer autoloader"
  ls "$MODELS"/*.gguf >/dev/null 2>&1 || echo "WARNING: no GGUF files in $MODELS"
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_brew() {
  say "brew: packages  [needs Homebrew to be allowed: QUESTIONS.md]"
  command -v brew >/dev/null || die "Homebrew missing. Install it (https://brew.sh) or use MacPorts/own builds of cmake, php >= 8.4, autoconf, automake, libtool."
  # php: Homebrew's php formula (8.5.x at the time of writing; skein-std needs >= 8.4) ships phpize/php-config and compiles intl and mbstring in
  brew install cmake pkg-config autoconf automake libtool php
  "$PHP" -r 'exit(PHP_VERSION_ID >= 80400 ? 0 : 1);' || die "PHP $("$PHP" -r 'echo PHP_VERSION;') is older than 8.4 (skein-std/composer.json)"
  "$PHP" -v | head -1
  "$PHP" -r 'echo PHP_ZTS ? "ZTS build: not tested with php-skein\n" : "NTS build\n";'
  [ -x "$PHP_BIN/phpize" ] || die "no phpize in $PHP_BIN (set PHP_BIN)"
  command -v glibtoolize >/dev/null || command -v libtoolize >/dev/null || die "libtool missing (brew install libtool)"
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_llama() {
  say "llama: ggml/llama.cpp with Metal (what the plugin links and what we benchmark against) and a CPU-only build (the oracle)"
  # Metal: GGML_METAL_EMBED_LIBRARY=ON compiles the .metal source at first use, so the Command Line Tools suffice. GGML_BACKEND_DL must stay OFF: the plugin never calls
  # ggml_backend_load_all(). CMAKE_BUILD_RPATH=@loader_path lets libggml.dylib find libggml-metal/-cpu/-blas next to it   [R1]
  # GGML_ACCELERATE=OFF, GGML_BLAS=OFF: ggml-cpu's sums as on Linux (Accelerate's vDSP sums vec_sum in Float32 where ggml sums in double, which moved
  # ggml-cpu's gradients past 1e-5; Accelerate's BLAS would multiply the larger CPU products in its own order): one meaning of ggml-cpu on every platform
  cmake -S "$LLAMA" -B "$LLAMA/build-metal" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=OFF \
        -DGGML_ACCELERATE=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_RPATH=@loader_path
  cmake --build "$LLAMA/build-metal" -j "$JOBS" --target llama llama-bench llama-cli
  # CPU oracle: no Metal, no Accelerate, so it is the same integer-dot-product CPU path the Linux comparisons used
  cmake -S "$LLAMA" -B "$LLAMA/build-cpu" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
        -DCMAKE_BUILD_RPATH=@loader_path
  cmake --build "$LLAMA/build-cpu" -j "$JOBS" --target llama
  ls "$METAL_BIN"/libggml*.dylib "$METAL_BIN"/libllama.dylib
  echo "-- rpaths of libggml.dylib (expect @loader_path):"; otool -l "$METAL_BIN/libggml.dylib" | grep -A2 LC_RPATH || echo "none (R1: plugin rpath must carry it)"
  local m; m=$(first_model || true)
  if [ -n "$m" ]; then
    say "llama: Metal smoke test on $(basename "$m") (expect 'ggml_metal_device_init' with the GPU name, 'has unified memory = true', 'recommendedMaxWorkingSetSize')"
    with_timeout 300 "$METAL_BIN/llama-bench" -m "$m" -ngl 99 -p 16 -n 16 -r 1 2>&1 | tail -25
  fi
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_greedy() {
  say "greedy: tools/gguf/llama-greedy.c against the CPU build (oracle) and the Metal build (control, NGL=99)"
  for v in cpu metal; do
    local bin=$LLAMA/build-$v/bin
    cc -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" "$SKEIN/tools/gguf/llama-greedy.c" "$bin/libllama.dylib" -Wl,-rpath,"$bin" -o "$BUILD/llama-greedy-$v"   # the file's comment says libllama.so
  done
  ls -l "$BUILD"/llama-greedy-*
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_patch() {
  say "patch: nothing to do (the repo builds on macOS as it is: B1 B2 B3 B4 R2 R3 W1-W4 W7 are fixed there)"
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
cmake_args() { echo -DSKEIN_PLUGIN_ONNXRUNTIME=OFF -DSKEIN_PLUGIN_GGML=ON "-DGGML_LIB_DIR=$METAL_BIN" "-DGGML_INCLUDE_DIR=$LLAMA/ggml/include"; }   # B3: onnxruntime plugin does not build on macOS

stage_core() {
  say "core: libskein + the ggml plugin  [B5-unverified: libc++ include errors may show up here, fix them one #include at a time]"
  # shellcheck disable=SC2046
  cmake -S "$SKEIN" -B "$BUILD/cmake" -DCMAKE_BUILD_TYPE=RelWithDebInfo $(cmake_args)
  cmake --build "$BUILD/cmake" -j "$JOBS" 2>&1 | tee "$BUILD/core-build.log"
  ls -l "$BUILD/cmake/core/"libskein*.dylib "$PLUGIN" || die "libskein or the ggml plugin was not produced"
  echo "-- plugin dependencies:"; otool -L "$PLUGIN"
  (cd "$BUILD/cmake" && ctest --output-on-failure)       # core_smoke only
  echo "-- the plugin loads and sees Metal? (expect a ggml-metal:0 style device line)"
  SKEIN_PLUGIN_PATH="$PLUGIN" SKEIN_DEBUG=1 "$BUILD/cmake/tests/core_smoke" 2>&1 | tail -5 || true
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_php() {
  say "php: ext-buffers, php-skein, the test extension via tools/build.sh"
  export PHP_BIN BUFFERS_SRC CMAKE_ARGS="-DCMAKE_BUILD_TYPE=RelWithDebInfo $(cmake_args)"
  "$SKEIN/tools/build.sh" "$BUILD" || { tail -40 "$BUILD/build.log"; die "php build failed (see $BUILD/build.log)"; }
  "$PHP" -n -d extension="$BUILD/buffers/modules/buffers.so" -d extension="$BUILD/php/modules/skein.so" -r '
    echo "skein loaded; backends: ", json_encode(Skein\backends()), "\n";'
  SKEIN_PLUGIN_PATH="$PLUGIN" "$PHP" -n -d extension="$BUILD/buffers/modules/buffers.so" -d extension="$BUILD/php/modules/skein.so" -r '
    echo "with the ggml plugin: ", json_encode(Skein\backends()), "\n"; if (!isset(Skein\backends()["ggml"])) { fwrite(STDERR, "ggml plugin not loaded (SKEIN_DEBUG=1 shows dlopen errors; check R1: otool -L)\n"); exit(1); }'
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_tests() {
  say "tests: C smoke (done in core), core phpt, ggml phpt, skein-std"
  export SKEIN_PROFILE=none
  say "tests: core phpt (reference backend + test extension; expect no FAIL)"
  "$SKEIN/tools/run-phpt.sh" "$PHP" "$BUILD" "$SKEIN/bindings/php/tests" || echo "!! core phpt failures: read the diff above"

  say "tests: ggml phpt on Metal (device-agnostic expectations). A FAIL that is only numeric is the interesting kind (W5: half-precision activation in mul_mm)."
  "$SKEIN/tools/run-phpt-ggml.sh" "$PHP" "$BUILD" || echo "!! ggml phpt failures: read the diff above"

  say "tests: skein-std (the plugin path is overridden: the repo's run.sh defaults to the onnxruntime plugin, W8)"
  local ext=""
  "$PHP" -n -m | grep -qi '^intl$'     || ext="$ext -d extension=intl"        # Homebrew compiles them in; only load if missing
  "$PHP" -n -m | grep -qi '^mbstring$' || ext="$ext -d extension=mbstring"
  # shellcheck disable=SC2086
  (cd "$SKEIN/bindings/php/skein-std/tests" && SKEIN_PLUGIN_PATH="$PLUGIN" SKEIN_PROFILE=none "$PHP" -n -d memory_limit=-1 $ext \
      -d extension="$BUILD/buffers/modules/buffers.so" -d extension="$BUILD/php/modules/skein.so" run.php 2>&1 | tail -60) || true
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
write_tokcheck() { cat > "$BUILD/tokcheck.php" <<'PHPEOF'
<?php
// usage: php tokcheck.php <model.gguf> check|bench      env: SKEIN, DTYPE, GGML_DEVICE, GREEDY_CPU, GREEDY_METAL
// check: greedy decoding on the ggml Metal device against llama.cpp's CPU build (oracle) and llama.cpp's Metal build (control), on a short prompt (matrix-vector kernels)
//        and a long one (prefill above 8 tokens: Metal's matrix-matrix kernel, W5). Same near-tie rule as skein-std/tests/GgufTest.php.
// bench: steady decode tokens/s of skein on the device (after the first token).
require getenv('SKEIN') . '/bindings/php/skein-std/vendor/autoload.php';
use Buffers\DType;
use Skein\models\Generator;

[$_, $file, $mode] = $argv + [null, null, 'check'];
$dtype = match (strtolower(getenv('DTYPE') ?: 'float32')) { 'float16' => DType::Float16, 'bfloat16' => DType::BFloat16, default => DType::Float32 };
$dev = getenv('GGML_DEVICE') ?: (Skein\backends()['ggml'][0] ?? null);
if (!$dev) { fwrite(STDERR, "no ggml device: " . json_encode(Skein\backends()) . "\n"); exit(1); }
$model = Skein\models\load($file, $dtype);
$tok = Skein\tokenizers\load($file);

if ($mode === 'bench') {
    $ids = $tok->encode('The capital of France is');
    $gen = new Generator($model, 512, ['backend' => 'ggml', 'device' => $dev]);
    $n = 0; $t1 = null;
    foreach ($gen->generate($ids, 128, ['temperature' => 0.0, 'top_p' => 1.0, 'top_k' => 0, 'seed' => null, 'stop' => []]) as $id) { if ($n++ === 0) $t1 = microtime(true); }
    $dt = microtime(true) - $t1;
    printf("skein %s %s %s: %.1f tokens/s decode (%d tokens)\n", basename($file), $dev, $dtype->name, ($n - 1) / $dt, $n);
    exit(0);
}

$prompts = [
    'short' => 'The capital of France is',
    'long' => 'Below is a list of facts about rivers. The Nile flows north through Egypt into the Mediterranean. The Amazon crosses Brazil and carries more water than any other river. The Danube passes ten countries. The Rhine rises in the Alps. Question: which of these rivers flows through the most countries? Answer:',
];
$status = 0;
foreach ($prompts as $name => $prompt) {
    $n = 16;
    $ref = [];
    foreach (['cpu' => 'GREEDY_CPU', 'metal' => 'GREEDY_METAL'] as $k => $env) {
        $cmd = ($k === 'metal' ? 'NGL=99 ' : '') . escapeshellarg(getenv($env)) . ' ' . escapeshellarg($file) . " $n " . escapeshellarg($prompt) . ' 2>/dev/null';
        $ref[$k] = json_decode((string)shell_exec($cmd), true);
        if (!is_array($ref[$k])) { echo "  $name: llama.cpp $k gave no result ($cmd)\n"; $status = 1; }
    }
    $p = $tok->encode($prompt);
    $gen = new Generator($model, max(64, count($p) + $n + 8), ['backend' => 'ggml', 'device' => $dev]);
    $gen->feed(array_slice($p, 0, -1));
    $last = end($p);
    $ours = [];
    for ($k = 0; $k < $n; $k++) {
        $gen->step($last, true);
        $l = $gen->logits()->jsonSerialize()[0];
        arsort($l);
        $top = array_slice($l, 0, 2, true);
        [$b, $s] = array_keys($top);
        $ours[] = [$b, $s, $top[$b], $top[$b] - $top[$s]];
        $last = $b;
    }
    foreach ($ref as $k => $r) {
        if (!is_array($r)) continue;
        $verdict = $p === $r['prompt'] ? 'identical' : 'PROMPT TOKENS DIFFER ' . json_encode($p) . ' vs ' . json_encode($r['prompt']);
        if ($verdict === 'identical') {
            foreach ($ours as $i => [$b, $s, $t, $g]) {
                [$lb, $ls, $lt, $lg] = $r['ids'][$i];
                if ($b === $lb) continue;
                $near = $s === $lb && $ls === $b && min($g / abs($t), $lg / abs($lt)) < 0.02;
                $verdict = ($near ? 'near-tie' : 'DIFFERENT') . " at step $i: ours $b (second $s, gap " . round($g, 3) . ") vs llama.cpp-$k $lb (second $ls, gap " . round($lg, 3) . ')';
                if (!$near) $status = 1;
                break;
            }
        }
        printf("  %-5s %s vs llama.cpp %-5s: %s\n", $name, $dev, $k, $verdict);
    }
    if (is_array($ref['cpu'] ?? null) && is_array($ref['metal'] ?? null)) {
        $same = array_column($ref['cpu']['ids'], 0) === array_column($ref['metal']['ids'], 0);
        printf("  %-5s (llama.cpp cpu vs llama.cpp metal: %s)\n", $name, $same ? 'identical' : 'differ: the oracle itself is not unique here');
    }
}
exit($status);
PHPEOF
}

stage_tokens() {
  say "tokens: skein ggml-metal vs llama.cpp CPU (oracle) and Metal (control), per GGUF in $MODELS  [Metal multiplies block-quantised weights as they are (R2), so 7B/30B fit as on Vulkan; W5 for the long prompt]"
  write_tokcheck
  local ext=""
  "$PHP" -n -m | grep -qi '^intl$'     || ext="$ext -d extension=intl"
  "$PHP" -n -m | grep -qi '^mbstring$' || ext="$ext -d extension=mbstring"
  export SKEIN SKEIN_PROFILE=none DTYPE SKEIN_PLUGIN_PATH="$PLUGIN" GREEDY_CPU="$BUILD/llama-greedy-cpu" GREEDY_METAL="$BUILD/llama-greedy-metal"
  for m in "$MODELS"/*.gguf; do
    say "tokens: $(basename "$m") (DTYPE=$DTYPE)"
    # shellcheck disable=SC2086
    with_timeout 1800 "$PHP" -n -d memory_limit=-1 $ext -d extension="$BUILD/buffers/modules/buffers.so" -d extension="$BUILD/php/modules/skein.so" "$BUILD/tokcheck.php" "$m" check || echo "  -> CHECK FAILED for $(basename "$m")"
  done
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stage_bench() {
  say "bench: decode speed, skein ggml-metal vs llama.cpp's own Metal build, same ggml tree, same GGUF. DTYPE=float32 is the GGUF models' definition (Float16 caches), as llama.cpp"
  write_tokcheck
  local ext=""
  "$PHP" -n -m | grep -qi '^intl$'     || ext="$ext -d extension=intl"
  "$PHP" -n -m | grep -qi '^mbstring$' || ext="$ext -d extension=mbstring"
  export SKEIN SKEIN_PROFILE=none DTYPE SKEIN_PLUGIN_PATH="$PLUGIN"
  printf 'model\tskein_tok_s_line\n'
  for m in "$MODELS"/*.gguf; do
    say "bench: $(basename "$m")"
    echo "-- llama.cpp Metal (llama-bench -ngl 99, pp512 and tg128, 3 runs)"
    with_timeout 1200 "$METAL_BIN/llama-bench" -m "$m" -ngl 99 -p 512 -n 128 -r 3 2>&1 | tail -6 || echo "  llama-bench failed"
    echo "-- skein ggml-metal (DTYPE=$DTYPE)"
    # shellcheck disable=SC2086
    with_timeout 1800 "$PHP" -n -d memory_limit=-1 $ext -d extension="$BUILD/buffers/modules/buffers.so" -d extension="$BUILD/php/modules/skein.so" "$BUILD/tokcheck.php" "$m" bench || echo "  skein bench failed"
    echo "-- node/time detail for the last run:  SKEIN_GGML_TRACE=1 DTYPE=$DTYPE php ... tokcheck.php <model> bench  (stderr)"
  done
}

# ---------------------------------------------------------------------------------------------------------------------------------------------------
stages=("$@"); [ ${#stages[@]} -gt 0 ] || stages=(check brew llama greedy patch core php tests tokens bench)
for s in "${stages[@]}"; do "stage_$s"; done
say "done: ${stages[*]}"
