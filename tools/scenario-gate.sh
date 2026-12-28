#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# tools/scenario-gate.sh: the scenario gate, the fast merge check (target: under 20 minutes wall; ~2 to 3 on a free 3090 and black).
#
# usage: BUILD=<build dir on this machine> BLACK_BUILD=<build dir on black> tools/scenario-gate.sh [--record] [filter]
#   runs bindings/php/skein-std/tests/scenarios/run.php on the 3090 (here, under runs/gpu.lock) and on black (via ~/skein-rpc/run-guarded.sh) in parallel and
#   prints one table: a row per check, PASS or FAIL, a machine in front. Exit 1 when any row failed. --record writes the speeds of this run as the
#   baseline (scenarios/baseline.json, per machine and device); a filter keeps the scenarios whose name contains it. BLACK_BUILD empty: the 3090 only;
#   BUILD empty: black only. The tree is read on black through the mount ~/skein-home (this repo's /home-lvm/frode/skein).
#
# What a scenario is: a realistic end-to-end run, dense with checks, in one process (each file below is one process, run in a pseudo terminal so
# libskein's hints can be counted). Every one asserts, in one pass:
#   - values against the reference backend, transformers' own logits and PyTorch's losses (the fixtures' expected.json, families-torch.json);
#   - the compile count of each phase (the hint lines, code "compile") against a bound; steady phases compile nothing;
#   - the card's memory after everything is freed, back to its starting point within a slack derived from the run (10% of its peak, at least 64 MiB);
#   - no weight moves in a steady step: the plan's run_input_copies / run_result_reads, and the parameters and optimizer state on the device;
#   - the same seed giving bit-identical results (sampling, the VAE's noise, a save + resume in the middle of training);
#   - the time of a steady step against the recorded baseline, with a factor of 3: only to catch big regressions.
# The scenarios (tests/scenarios/): a (llm.php) llama-tiny, b (llm.php) qwen3_5-tiny with its gated delta-net layers: step logits, greedy tokens, six
#   prompts of mixed lengths one by one and as a batch, sampling with a seed, the weights saved and loaded again; c (train.php) a VAE drawing its noise
#   in the graph and a transformer trained, saved, resumed and trained on; d (place.php) a synthetic ~480 MB Llama placed over the card and the CPU under
#   a budget derived from its own reported weights (fixed device profile, estimates only), and the card's memory after a project is freed, and a weight
#   moved to the card first held once; e (lang.php) SkeinLang recipes (model.skein) giving the classes' tokens, and SK_E_UNSUPPORTED as an Error.
# Isolation: no fixed byte figures (budgets and slacks come from the run's own reported figures), no machine speeds (a fixed profile and estimates), no
#   order between scenarios, models made synthetic or from the repo's fixtures (nothing to download).
# What stays in the slower nightly tier (all3.sh's steps): the full phpt and ggml phpt passes, ctest, SkeinLang conformance and its lowered runs on
#   three targets, the whole skein-std suite, the real models (SmolLM2, Qwen, Bonsai, SD), the memory gate's 40 rows, the stability gate, the
#   diffops (1100 cases x 5 targets), the GGUF correctness gate (8 B models) and every device but the first of each kind.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
S=$ROOT/bindings/php/skein-std
ARGS="$*"
T=$(mktemp -d); trap 'rm -rf $T' EXIT
[ -f $S/vendor/autoload.php ] || composer dump-autoload -q --working-dir=$S
. /home-lvm/frode/skein/runs/r5/env.sh >/dev/null 2>&1
pids=()
if [ -n "$BUILD" ]; then
  ( cd $S/tests/scenarios && flock -w 3600 /home-lvm/frode/skein/runs/gpu.lock setsid -w timeout -k 10 1500 systemd-run --user --scope -q -p MemoryMax=40G -p MemorySwapMax=0 \
      env BUILD=$BUILD SKEIN_PLUGIN_PATH=$BUILD/cmake/plugins/ggml/libskein-backend-ggml.so php -n run.php $ARGS > $T/3090.out 2>&1; echo "exit $?" >> $T/3090.out ) &
  pids+=($!)
fi
if [ -n "$BLACK_BUILD" ]; then
  R=$(echo $S | sed 's#^/home-lvm/frode/skein#~/skein-home#')
  ( ssh black "cd $R/tests/scenarios && ~/skein-rpc/run-guarded.sh 1500 env PATH=\$HOME/skein-cleanup1/bin:\$PATH BUILD=$BLACK_BUILD SKEIN_PLUGIN_PATH=$BLACK_BUILD/cmake/plugins/ggml/libskein-backend-ggml.so php -n run.php $ARGS" > $T/black.out 2>&1; echo "exit $?" >> $T/black.out ) &
  pids+=($!)
fi
wait "${pids[@]}"
bad=0
for m in 3090 black; do
  [ -f $T/$m.out ] || continue
  grep -v '^exit' $T/$m.out | grep -E '^(compiles|scenario|time|PROCESS)|^SCENARIOS|^scenarios' | grep -vE '^(SCENARIOS|scenarios)' | sed "s/^/$m  /"
  rc=$(grep '^exit' $T/$m.out | tail -1 | cut -d' ' -f2)
  [ -z "$rc" ] && rc=1
  [ "$rc" != 0 ] && { bad=1; grep -vE '^(compiles|scenario|time|PROCESS)|^$' $T/$m.out | head -5 | sed "s/^/$m  ($m run) /"; }
done
[ $bad = 0 ] && echo "SCENARIO GATE: PASS" || echo "SCENARIO GATE: FAIL"
exit $bad
