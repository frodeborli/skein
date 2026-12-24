--TEST--
Device profile: one location, the cache directory's profile.json ($SKEIN_PROFILE aside); the old ~/.cache/buffers/profile.json is not read (round 54)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_CACHE_DIR=/tmp/skein-profile-location-cache
HOME=/tmp/skein-profile-location-home
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input};

putenv('SKEIN_PROFILE');   /* (unset: the location under test) */
putenv('BUFFERS_PROFILE=/tmp/skein-profile-location-home/.cache/buffers/profile.json');
$cache = '/tmp/skein-profile-location-cache'; $old = '/tmp/skein-profile-location-home/.cache/buffers';
@mkdir($cache, 0777, true); @mkdir($old, 0777, true);
@unlink("$cache/profile.json");
$stale = json_encode(['version' => 1, 'fingerprint' => 'drivers|0.0|nvidia-1;', 'devices' => []]);
file_put_contents("$old/profile.json", $stale);
$place = function (int $n) {   /* (another graph each time: a compiled placement is kept per graph structure) */
    $x = new Input('x', DType::Float32, [4]);
    for ($i = 0; $i < $n; $i++) $x = $x * 2.0;
    (new Skein\Project(backend: 'auto', options: ['devices' => ['reference:cpu']]))->placement((new Graph(['y' => $x])));
};
echo "only the old file and \$BUFFERS_PROFILE:\n";
$place(1);
echo "the cache directory's:\n";
file_put_contents("$cache/profile.json", $stale);
$place(2);
unlink("$cache/profile.json"); unlink("$old/profile.json");
?>
--CLEAN--
<?php   /* (compiler round 19) the test's cache directory and home (a GPU driver writes its own caches there) were left in /tmp */
$rm = function (string $d) use (&$rm) { foreach (array_diff(@scandir($d) ?: [], ['.', '..']) as $e) { is_dir("$d/$e") && !is_link("$d/$e") ? $rm("$d/$e") : @unlink("$d/$e"); } @rmdir($d); };
$rm('/tmp/skein-profile-location-cache'); $rm('/tmp/skein-profile-location-home');
?>
--EXPECTF--
only the old file and $BUFFERS_PROFILE:
the cache directory's:

Notice: %s: The device profile /tmp/skein-profile-location-cache/profile.json was measured on other hardware or drivers (it has no 'drivers|%s'); run bin/skein-profile to refresh it (it is used as it is) in %s on line %d
