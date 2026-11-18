<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Linear algebra (numpy.linalg, torch.linalg, jax.numpy.linalg): compositions of libskein's primitives, so every backend runs them and grad()
 * differentiates them. No new primitive: each factorisation is the textbook algorithm written as a Scan over its columns (or Jacobi rounds),
 * whose body is a few matrix products and masks. A matrix is the last two axes; every leading axis is a batch.
 *
 *   Cholesky, TriangularSolve       column by column (n steps of O(n^2))
 *   LuFactor (partial pivoting)     column by column, the pivot the first largest |value| (as LAPACK's getrf)
 *   Qr                              Householder reflections, LAPACK's sign convention (R's diagonal may be negative)
 *   Eigh, Svd                       Jacobi rotations in parallel rounds (n/2 disjoint pairs a round), a fixed number of sweeps; their gradients are
 *                                   the analytic ones (CustomVjp), as JAX's
 *   Det, Slogdet, Solve, Inv        from LuFactor;  Pinv, Lstsq: from Svd (the minimum-norm solution; rank deficiency allowed)
 *
 * Conventions (where the libraries agree, theirs; else JAX's): Cholesky and Eigh read the symmetric part (a + a^T) / 2; a matrix that is not
 * positive definite gives NaN from Cholesky (JAX; torch raises); eigenvalues ascend, singular values descend; each eigenvector, and each pair of
 * singular vectors, is signed so that its largest |component| (the first of equal ones) is positive (the libraries leave the sign to LAPACK).
 * The gradients of Eigh and Svd are those of distinct eigenvalues (singular values): within a degenerate space the vectors are not unique and
 * the cotangent of the vectors there is ignored (torch gives inf or NaN). Not provided: complex matrices, eig (non-symmetric), matrix functions.
 */

namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{Expression, Permute};

/** the transpose of the last two axes (torch's x.mT) */
final class MatrixTranspose extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        $p = range(0, $x->ndim - 1);
        [$p[$x->ndim - 2], $p[$x->ndim - 1]] = [$p[$x->ndim - 1], $p[$x->ndim - 2]];
        parent::__construct(new Permute($x, $p));
    }
}
