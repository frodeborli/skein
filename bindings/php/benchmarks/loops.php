<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* The hot loops of bench.php. They live in a required file because opcache (and so the JIT) never caches the script named on the command line. */
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use function Skein\{add, mul, sum, reshape, matmul, where, cast, slice, permute};

function bench_call_add_inputs(int $n, $x, $y): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = add($x, $y); } return hrtime(true) - $t; }
function bench_call_add_scalar(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = add($x, 1); } return hrtime(true) - $t; }
function bench_op_add(int $n, $x, $y): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = $x + $y; } return hrtime(true) - $t; }
function bench_op_add_scalar(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = $x + 1.5; } return hrtime(true) - $t; }
function bench_op_neg(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = -$x; } return hrtime(true) - $t; }
function bench_call_tensor(int $n, $a, $b): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = add($a, $b); } return hrtime(true) - $t; }
function bench_call_sum(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = sum($x, 1); } return hrtime(true) - $t; }
function bench_call_reshape(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = reshape($x, [-1, 4]); } return hrtime(true) - $t; }
function bench_call_matmul(int $n, $a, $b): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = matmul($a, $b); } return hrtime(true) - $t; }
function bench_call_slice(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = slice($x, [[1, 3], [0, null, 2]]); } return hrtime(true) - $t; }
function bench_call_where(int $n, $c, $a, $b): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = where($c, $a, $b); } return hrtime(true) - $t; }
function bench_index(int $n, $x): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $e = $x[1]; } return hrtime(true) - $t; }

/** a chain of $n nodes: ((x + y) * 2 + y) * 2 ... */
function build_chain(int $n, $x, $y) { $e = $x; for ($i = 0; $i < $n; $i++) { $e = $i & 1 ? mul($e, 2) : add($e, $y); } return $e; }
function bench_chain(int $reps, int $n, $x, $y): int { $t = hrtime(true); for ($i = 0; $i < $reps; $i++) { $e = build_chain($n, $x, $y); } return hrtime(true) - $t; }
function bench_graph_new(int $reps, $e): int { $t = hrtime(true); for ($i = 0; $i < $reps; $i++) { $g = new Graph(['y' => $e]); } return hrtime(true) - $t; }
function bench_graph_compute(int $n, $g, array $in): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = $g->compute($in); } return hrtime(true) - $t; }
function bench_project_compute(int $n, $p, $g, array $in): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = $p->compute($g, $in); } return hrtime(true) - $t; }
function bench_expr_compute(int $n, $e, array $in): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = $e->compute($in); } return hrtime(true) - $t; }
function bench_expr_rebuild_compute(int $n, $x, array $in): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = add(mul($x, 2), 1)->compute($in); } return hrtime(true) - $t; }
function bench_rebuild_tensor_compute(int $n, $tensor): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = add(mul($tensor, 2), 1)->compute(); } return hrtime(true) - $t; }
function bench_scalar_compute(int $n, $x, array $in): int { $t = hrtime(true); for ($i = 0; $i < $n; $i++) { $r = (mul($x, $i) + 0.5)->compute($in); } return hrtime(true) - $t; }
