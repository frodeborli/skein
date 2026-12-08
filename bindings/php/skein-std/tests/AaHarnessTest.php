<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (widen round 14) the harness itself; this file sorts first, before any test sets anything */

t('the harness: no PHP memory limit for a test run with or without a filter (it was the ini_set() of an earlier test: a filtered run lacked it)', function () {
    check(ini_get('memory_limit') === '-1', 'memory_limit is ' . ini_get('memory_limit'));
});
