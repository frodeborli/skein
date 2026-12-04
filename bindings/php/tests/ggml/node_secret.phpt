--TEST--
ggml: (round 104) a client with the wrong secret is refused by the skein-node (HMAC-SHA256 of the node's nonce): the node backend is not there, a warning says why, the node's log names the refusal
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret);
node_client($addr, node_secret());
set_error_handler(function ($no, $msg) use ($addr) { echo "warning: ", str_replace($addr, 'ADDR', $msg), "\n"; return true; });
var_dump(isset(Skein\backends()['node']));
usleep(200000);
var_dump(str_contains(file_get_contents($log), 'wrong secret: refused'));
?>
--EXPECTF--
warning: %sskein node ADDR is not used: skein-node n1 refused the connection: the shared secret differs
bool(false)
bool(true)
