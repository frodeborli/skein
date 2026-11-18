--TEST--
Device profile: the fingerprint names the devices and the drivers (the kernel release; NVIDIA's module version where loaded), is the same on every call (nothing volatile), and a profile measured under other drivers is reported stale once, naming what it lacks; one with this machine's fingerprint is not
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};

$fp = Skein\devices_fingerprint();
echo $fp === Skein\devices_fingerprint() ? "the same on every call\n" : "changed between calls\n";
echo preg_match('/^drivers\|' . preg_quote(php_uname('r'), '/') . '(\|macos-\w+)?(\|nvidia-[0-9.]+)?;/', $fp) ? "the drivers first\n" : "no drivers: $fp\n";
echo str_contains($fp, 'reference:cpu|host|') ? "the devices\n" : "no devices: $fp\n";

$file = sys_get_temp_dir() . '/skein-profile-' . getmypid() . '.json';
$place = function (string $fingerprint, int $n) use ($file) {   /* (another graph each time: a compiled placement is kept per graph structure) */
    file_put_contents($file, json_encode(['version' => 1, 'fingerprint' => $fingerprint, 'devices' => []]));
    putenv("SKEIN_PROFILE=$file");
    $x = new Input('x', DType::Float32, [4]);
    for ($i = 0; $i < $n; $i++) $x = $x * 2.0;
    (new Skein\Project(backend: 'auto', options: ['devices' => ['reference:cpu']]))->placement((new Graph(['y' => $x])));
};
echo "this machine's:\n";
$place($fp, 1);
echo "an older driver's:\n";
$place(preg_replace('/^drivers\|[^;]*;/', 'drivers|5.15.0-1-generic|nvidia-470.1;', $fp), 2);
unlink($file);
?>
--EXPECTF--
the same on every call
the drivers first
the devices
this machine's:
an older driver's:

Notice: %s: The device profile %s was measured on other hardware or drivers (it has no 'drivers|%s'); run bin/skein-profile to refresh it (it is used as it is) in %s on line %d
