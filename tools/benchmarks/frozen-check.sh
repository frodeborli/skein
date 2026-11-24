#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# frozen-check.sh <dir>...: a benchmark runs from a frozen copy (git archive of a commit, or an installed package), never from a tree being
# edited (round 96: edits to a live skein-std during a benchmark session broke its Skein rows). Refuses (exit 1) when a directory is inside a
# git work tree with uncommitted changes there; SKEIN_BENCH_LIVE=1 overrides (development runs, not published numbers).
[ "${SKEIN_BENCH_LIVE:-}" = 1 ] && exit 0
for d in "$@"; do
	[ -d "$d" ] || continue
	if git -C "$d" rev-parse --is-inside-work-tree >/dev/null 2>&1 && [ -n "$(git -C "$d" status --porcelain -- . 2>/dev/null)" ]; then
		echo "frozen-check: $d is in a git tree with uncommitted changes: benchmark a frozen copy (git archive of a commit), or set SKEIN_BENCH_LIVE=1 for a development run" >&2
		exit 1
	fi
done
