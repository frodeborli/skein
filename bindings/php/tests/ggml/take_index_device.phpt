--TEST--
ggml: take() of an index out of range raises the exception however the index reaches the device: a host input through the placement (backend 'auto'; round 74: its whole-program run refused it, and the general path ran it again with the input uploaded first, unchecked: index 254 of an axis of 5 read 0), and an index tensor already on the device (read back for the check)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{CpuDevice, DType, Tensor};
use Skein\{Cast, Graph, Input, Project, Take};
$bad = [];
$table = Tensor::fromArray([1.0, 2.0, 3.0, 4.0, 5.0], DType::Float32);
foreach (['Int64', 'Int32', 'UInt8'] as $dn) {
    $dt = constant(DType::class . "::$dn");
    $take = new Graph(['y' => new Take($table, new Input('i', $dt, [2]), 0)]);
    foreach (Skein\backends()['ggml'] as $d) {
        $projects = ['auto' => new Project(backend: 'auto', options: ['devices' => ["ggml:$d"]]), 'ggml' => new Project(backend: 'ggml', options: ['device' => $d])];
        foreach ($projects as $how => $p) {
            try { $r = $p->compute($take, ['i' => Tensor::fromArray([1, 254], $dt)])[0]->to(CpuDevice::get())->toArray(); $bad[] = "$dn $how $d host index 254: " . json_encode($r); }
            catch (Throwable $e) { if (!str_contains($e->getMessage(), 'index 254')) $bad[] = "$dn $how $d host index 254: " . $e->getMessage(); }
            $r = $p->compute($take, ['i' => Tensor::fromArray([4, 0], $dt)])[0]->to(CpuDevice::get())->toArray();
            if ($r !== [5.0, 1.0]) $bad[] = "$dn $how $d in range: " . json_encode($r);
        }
        /* an index computed by an earlier run, left on the device */
        $p = $projects['ggml'];
        $on = $p->compute(new Graph(['i' => new Cast(new Input('a', $dt, [2]), $dt)]), ['a' => Tensor::fromArray([1, 254], $dt)])[0];
        try { $r = $p->compute($take, ['i' => $on])[0]->to(CpuDevice::get())->toArray(); $bad[] = "$dn $d device index 254: " . json_encode($r); }
        catch (Throwable $e) { if (!str_contains($e->getMessage(), 'index 254')) $bad[] = "$dn $d device index 254: " . $e->getMessage(); }
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "index 254 of an axis of 5: an exception on every path\n";
?>
--EXPECT--
index 254 of an axis of 5: an exception on every path
