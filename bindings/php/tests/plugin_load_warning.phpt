--TEST--
A directory of plugins is loaded, and a plugin that does not load is a warning naming it and dlopen's reason (round 97: a directory loaded nothing, the prefix compared over 15 of its 16 characters; and a failed load said nothing)
--EXTENSIONS--
skein
--INI--
skein.plugins={PWD}/fixtures/broken-plugin
--FILE--
<?php
// SPDX-License-Identifier: MIT OR Apache-2.0
print_r(Skein\backends());
?>
--EXPECTF--
Warning: Skein\backends(): the plugin %sfixtures/broken-plugin/libskein-backend-broken.so does not load: %s in %s on line %d
Array
(
    [reference] => Array
        (
            [0] => cpu
        )

)
