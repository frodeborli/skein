<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * Every first-party source file carries the licence line (SPDX-License-Identifier: MIT OR Apache-2.0) at its top:
 *   C, C++, CUDA, Slang, SkeinLang (.skein): line 1, a // comment;
 *   PHP (.php, .inc): on the <?php line (line 1, or 2 after a #! line), so no line number moves;
 *   .phpt: on the <?php line that follows --FILE--;
 *   shell, Python, CMake: line 1 (2 after a #! line), a # comment; the SkeinLang grammar (.cpeg): line 1, a # comment; config.m4: line 1, dnl.
 * The files of git ls-files only; the vendored and generated ones in $skip keep what they have.
 *
 *   php tools/spdx.php         exit 1 and list the files without the line
 *   php tools/spdx.php --add   add it where it is missing
 */

const ID = 'SPDX-License-Identifier: MIT OR Apache-2.0';

/* not first-party code, or written by a tool from a file that has the line */
$skip = [
    'core/include/dlpack.h' => 'DLPack (DMLC), Apache-2.0, vendored unmodified',
    'plugins/pjrt/third_party/pjrt_c_api.h' => 'OpenXLA PJRT C API, Apache-2.0, vendored unmodified',
    '*_arginfo.h' => "written by php-src's gen_stub.php (tools/gen-arginfo.sh) from the .stub.php, which has the line",
];

$root = dirname(__DIR__);
exec('git -C ' . escapeshellarg($root) . ' ls-files', $files, $rc);
if ($rc !== 0) { fwrite(STDERR, "spdx.php: git ls-files failed (needs a git checkout)\n"); exit(2); }
$add = in_array('--add', $argv, true);

/* [comment prefix, where] of a file's kind, or null when it is not source */
function kind(string $f): ?array
{
    $base = basename($f);
    $ext = strtolower(pathinfo($f, PATHINFO_EXTENSION));
    if (in_array($ext, ['c', 'cc', 'cpp', 'h', 'hpp', 'cu', 'cuh', 'slang', 'skein'], true)) return ['// ', 'first'];
    if ($ext === 'cpeg') return ['# ', 'first'];
    if (in_array($ext, ['php', 'inc'], true)) return ['<?php // ', 'php'];
    if ($ext === 'phpt') return ['<?php // ', 'phpt'];
    if (in_array($ext, ['sh', 'py', 'cmake'], true) || $base === 'CMakeLists.txt') return ['# ', 'script'];
    if ($ext === 'm4') return ['dnl ', 'first'];
    if ($ext === '' && str_starts_with((string) @file_get_contents($f, false, null, 0, 2), '#!')) {
        return str_contains((string) file_get_contents($f, false, null, 0, 200), "\n<?php") ? ['<?php // ', 'php'] : ['# ', 'script'];
    }
    return null;
}

$missing = [];
$odd = [];
foreach ($files as $rel) {
    foreach ($skip as $pat => $_) if (fnmatch($pat, $rel) || fnmatch($pat, basename($rel))) continue 2;
    $f = "$root/$rel";
    if (!is_file($f) || !($k = kind($f))) continue;
    [$prefix, $where] = $k;
    $lines = explode("\n", file_get_contents($f));
    $shebang = str_starts_with($lines[0], '#!');
    $at = match ($where) {
        'first' => 0,
        'script' => $shebang ? 1 : 0,
        'php' => $shebang ? 1 : 0,
        'phpt' => ($n = array_search('--FILE--', $lines, true)) === false ? null : $n + 1,
    };
    if ($at === null) { $odd[] = "$rel: no --FILE-- section"; continue; }
    $line = $lines[$at] ?? '';
    if (str_contains($line, ID)) continue;
    if (!$add) { $missing[] = $rel; continue; }
    if ($where === 'php' || $where === 'phpt') {
        if ($line !== '<?php') { $odd[] = "$rel: line " . ($at + 1) . " is not '<?php'"; continue; }
        $lines[$at] = '<?php // ' . ID;
    } else {
        array_splice($lines, $at, 0, [$prefix . ID]);
    }
    file_put_contents($f, implode("\n", $lines));
    $missing[] = $rel;
}

foreach ($odd as $o) fwrite(STDERR, "spdx.php: $o\n");
if ($add) { echo count($missing), " files given the licence line\n"; exit($odd ? 1 : 0); }
if ($missing || $odd) {
    fwrite(STDERR, count($missing) . " first-party source files without '" . ID . "' at the top (php tools/spdx.php --add):\n  " . implode("\n  ", $missing) . "\n");
    exit(1);
}
echo "every first-party source file has the licence line (skipped: " . implode(', ', array_keys($skip)) . ")\n";
