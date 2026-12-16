#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# usage: tools/pie/check-install.sh <php> <extension dir>   - an installed extension (make install, PIE) does not depend on the build tree: the run paths of
# skein.so and of the ggml plugin name only places beside themselves, and skein.so loads without LD_LIBRARY_PATH. Run it after moving the build directory away.
set -e
php=$1; ext=$2
[ -f "$ext/skein.so" ] || { echo "no $ext/skein.so" >&2; exit 2; }
rp() { readelf -d "$1" | sed -n 's/.*\(RUNPATH\|RPATH\).*\[\(.*\)\].*/\2/p'; }
a=$(rp "$ext/skein.so"); b=$(rp "$ext/skein/plugins/libskein-backend-ggml.so")
[ "$a" = '$ORIGIN/skein' ] || { echo "FAIL skein.so run path is '$a', not \$ORIGIN/skein" >&2; exit 1; }
case "$b" in *'$ORIGIN/..'*) ;; *) echo "FAIL the plugin's run path '$b' lacks \$ORIGIN/.." >&2; exit 1 ;; esac
for p in $(echo "$b" | tr ':' ' '); do case "$p" in ''|'$ORIGIN'*) ;; *) echo "FAIL the plugin's run path names $p" >&2; exit 1 ;; esac; done
env -u LD_LIBRARY_PATH "$php" -n -d extension_dir="$ext" -d extension=buffers -d extension=skein -r 'exit(extension_loaded("skein") && function_exists("Skein\\backends") ? 0 : 1);' || { echo "FAIL skein.so does not load" >&2; exit 1; }
echo "ok: skein.so run path $a, plugin $b, loads"
