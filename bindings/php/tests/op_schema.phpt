--TEST--
op_schema(): an operation's operands, attributes, outputs and numerical contract; an unknown name is a ValueError
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$s = Skein\op_schema('attention_kv');
echo $s['name'], ' named=', var_export($s['named'], true), ' operands=', implode(',', array_column($s['operands'], 'name')), ' attributes=', implode(',', array_column($s['attributes'], 'name')), ' outputs=', implode(',', $s['outputs']), "\n";
echo 'contract: ', $s['contract'], "\n";
echo 'add: ', Skein\op_schema('add')['contract'], "\n";
try { Skein\op_schema('no_such_op'); } catch (ValueError $e) { echo get_class($e), "\n"; }
?>
--EXPECTF--
attention_kv named=true operands=q,k,v,k_cache,v_cache,position attributes=heads,kv_heads,scale,window,cache_layout,softcap,sinks,varlen outputs=y,k_cache,v_cache
contract: float: as attention; the caches exact
add: float: computed in double precision, rounded once
ValueError
