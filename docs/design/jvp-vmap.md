# Forward-mode AD (jvp) and vmap: a design note

Status: proposal (widen round 15). Nothing here is built yet. It records how the two transformations would fit libskein as it is, so the
work can be split and checked.

## What exists

- `sk_grad` (core/src/grad.cpp) is reverse mode over expressions: one pass in reverse topological order; `rule()` gives each primitive's
  operands their share of its gradient. A named operation is differentiated through its decomposition, or through its `_grad` operation
  where it has one (attention, rms_norm, softmax ...). Control flow: `scan` has a reverse scan, `while_loop` needs `max_trips` (the states are
  kept per iteration), `cond` differentiates the taken branch, `custom_vjp` carries its own backward function. The gradient graph is an
  ordinary graph, so `grad(grad(...))` works where every rule's own operations have rules.
- Complex values (widen round 15) follow torch's convention: a holomorphic f passes `g * conj(f'(z))`. The conjugate sits in the reverse rule
  only.
- The batch analysis (core/src/batch.cpp) follows a graph's declared batch axis through every operation and refuses the operations that mix
  rows. It answers "are the rows of this graph independent", for coalescing calls. It does not build anything.

## jvp

`Skein\jvp($y, ['x' => $x], ['x' => $tx])` returns `[$y, $ty]`: the value and its directional derivative along the tangents, both
expressions over the same inputs (the tangents may be Inputs too). `jvp(grad(...))` gives Hessian-vector products.

### The rules: one table of local derivatives, used by both modes

Most of grad.cpp's rules multiply the incoming gradient by a local derivative: exp by y, log by 1/x, sin by cos x, mul by the other
operand, div by 1/c and -y/c. Forward mode multiplies the incoming tangent by the same factor, without the conjugate:

| operation class | vjp (today) | jvp |
|---|---|---|
| elementwise f(x) | `g * conj(f'(x))` | `f'(x) * tx` |
| elementwise f(a, c) | `g * conj(∂f/∂a)`, `g * conj(∂f/∂c)`, unbroadcast | `∂f/∂a * ta + ∂f/∂c * tc` (broadcast, no unbroadcast) |
| linear (reshape, permute, slice, pad, concat, broadcast_to, sum, take, scatter_add, update_slice, cast, where's branches, real, imag, complex) | the transposed op | the same op applied to the tangents |
| matmul | `g conj(c)^T`, `conj(a)^T g` | `ta c + a tc` |
| max, topk values, scatter_max/min, prod | positional rules | the tangent at the chosen positions (the same index computations) |
| integers, Bool, comparisons, indices | none | none (zero tangent) |

So the change to grad.cpp is a refactor before it is an addition: the elementwise rules become a table `deriv(op, operands, y) -> factors`
that both modes read, and the linear operations get a flag "apply yourself to the tangents". The positional rules (max, topk, scatter_max,
prod) each get a short jvp rule of their own. The jvp pass runs in topological order (forward), one tangent per value, and stops at values
that do not depend on a tangent (zero, never built).

### Named operations, custom_vjp, control flow

- Named operations: through their decomposition, as reverse mode without a `_grad` kernel. Fused jvp kernels (flash attention's forward
  tangent) are not needed for correctness and come later, if ever.
- `custom_vjp`: a function with only a backward rule has no forward rule. JAX refuses jvp of custom_vjp; libskein can do better with the
  transposition identity: for a linear map L = d f(x), `jvp(f)(x, v) = vjp(g -> vjp(f)(x, g))(0, v)` (the vjp of the vjp is the jvp). That
  costs two backward passes and needs only the existing rules, so it is also the fallback for any operation without a jvp rule, and the
  oracle for the rules that exist (both must agree).
- `scan`: the carry and its tangent are carried together; nothing is stored per iteration (forward mode composes with loops for free).
- `while_loop`: the same, and unlike reverse mode it needs no `max_trips`.
- `cond`: a cond over the jvp of each branch, the predicate unchanged.

### Checking it

tools/diffops gets a jvp column per target: for every case, random tangents for the float inputs, `torch.func.jvp` in Float64 as the oracle,
the same tolerance classes as the forward results. Every op that has a gradient case has a jvp case automatically. Complex cases check that
the tangent carries no conjugate.

## vmap

`Skein\vmap($f, inAxes: [...])`: from a function written for one example, one that takes a batch along the given axis of each input
(null: not batched) and returns results batched along axis 0. The use that matters is per-example gradients and Jacobians,
`vmap(grad(f))`, which no amount of broadcasting gives: grad sums over the batch.

### A graph transformation, not the batch analysis

vmap is a rewrite over the expression graph in topological order that tracks, for each value, where its batch axis is (or that it has
none), the representation batch.cpp's `Walk::axis` already uses. Each primitive has a batching rule that moves the axis where the operation
needs it and builds the batched operation:

- elementwise and where: operands with the batch axis moved to 0; unbatched operands get a leading axis of 1 (broadcast).
- reductions, softmax-like named ops over an axis: the axis index shifted by one.
- reshape, permute, broadcast_to, slice, pad, flip, concat: the batch axis prepended to the shape or permutation, the ranges extended with
  the full range.
- matmul: batched matmul (leading axes broadcast already); an unbatched weight stays a weight.
- take, scatter_add, set_rows: a batched gather/scatter (take_along_axis form, or indices offset by row times the axis size).
- topk, sort, cumulative ops: the axis shifted.
- named operations: most are rank-polymorphic in their leading axes (rms_norm, layer_norm, rope, attention over [B, H, T, D]); they get a flag
  and pass the batch through, the rest are decomposed first.
- control flow: scan carries batched values unchanged; a while_loop whose predicate is batched runs while any row is active and freezes the
  finished rows with a where (JAX's rule); a cond with a batched predicate computes both branches and selects.

The batch analysis stays what it is (the dynamic batcher's check). The two share the knowledge of which operations keep rows apart: an
operation batch.cpp accepts along axis k is one whose vmap rule is "shift the axis", and that list should live in one place.

### Checking it

For every diffops case: vmap of the case over a stacked batch of three inputs equals the three results stacked, exactly (the same
operations, the same order). Per-example gradients against `torch.func.vmap(torch.func.grad(...))` on the families' MLP and CNN.

## Order of work

1. The derivative table refactor in grad.cpp, with no change of behaviour (diffops and the gradient tests unchanged).
2. jvp of the primitives and the fallback through the transposition identity; diffops' jvp column.
3. jvp of scan, while_loop and cond.
4. vmap of the primitives, then of the named operations by flag, then control flow; per-example gradients as the acceptance test.

Risks: the positional rules (max with ties, scatter_max) must pick the same positions in both modes; vmap of an operation that reads a
captured tensor whose size depends on the batch (a Full of a symbolic shape) needs the symbolic batch dimension, which exists (the
`'batch'` dimension) but has not been through every rule.
