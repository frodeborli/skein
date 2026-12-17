--TEST--
out of memory at run time (issue #6): ggml-cuda aborts the process when its pool of temporary memory cannot grow on a full card (CUDA_CHECK of cuMemCreate; a server's decode step of a new batch size did this); now the run fails as Skein\DoesNotFitException and the process, the device and the project's other plans go on. The test hook pool_test=1 asks ggml-cuda's pool for more than the device has free at each run of a plan
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Skein\Project;
[$g, $in] = oom_graph(256);
$bad = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'pool_test' => 1]);
try { $bad->compute($g, $in); echo "no error\n"; } catch (Skein\DoesNotFitException $e) { echo "does not fit: ", str_contains($e->getMessage(), 'a run\'s temporary memory') ? 'a run\'s temporary memory' : $e->getMessage(), "\n"; }
try { $bad->compute($g, $in); echo "no error\n"; } catch (Skein\DoesNotFitException $e) { echo "again: does not fit\n"; }
$ok = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
echo "another project on the device: ", $ok->compute($g, $in)[0]->toArray()[0][0], "\n";
?>
--EXPECT--
does not fit: a run's temporary memory
again: does not fit
another project on the device: 1024
