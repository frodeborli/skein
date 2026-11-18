<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/bootstrap.php';
foreach (glob(__DIR__ . '/*Test.php') as $f) {
    require $f;
}
finish();
