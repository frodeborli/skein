<?php
require __DIR__ . '/bootstrap.php';
foreach (glob(__DIR__ . '/*Test.php') as $f) {
    require $f;
}
finish();
