--TEST--
Round 63: every function of the stubs exists, on every supported PHP (regression: on PHP 8.3 the arginfo that stock gen_stub.php writes has no entries for namespaced functions, so Skein\grad(), Skein\onnx\load() ... were missing there; tools/gen-arginfo.sh)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$n = 0;
foreach ([__DIR__ . '/../skein.stub.php', __DIR__ . '/../onnx/onnx.stub.php'] as $stub) {
    $src = file_get_contents($stub);
    preg_match('/^namespace ([\w\\\\]+);/m', $src, $ns);
    preg_match_all('/^function (\w+)\(/m', $src, $fns);
    foreach ($fns[1] as $f) {
        $n++;
        if (!function_exists("$ns[1]\\$f")) echo "missing: $ns[1]\\$f\n";
    }
}
echo $n > 15 ? "all $n there\n" : "only $n functions found in the stubs\n";
?>
--EXPECTF--
all %d there
