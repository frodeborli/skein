<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Take};

/** the rows of $table at $ids: torch.nn.functional.embedding */
final class Embedding extends Expression
{
    public function __construct(Tensor|Expression $ids, Tensor|Expression $table)
    {
        parent::__construct(new Take($table, $ids, 0));
    }
}
