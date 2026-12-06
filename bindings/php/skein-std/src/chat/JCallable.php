<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/** @internal a callable value (a macro, a builtin, a bound method) */
final class JCallable
{
    public function __construct(public readonly \Closure $fn) {}
}
